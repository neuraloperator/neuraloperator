# 3D filter bases for DISCO convolutions

import abc
import math
from typing import Tuple, Union

import torch


class FilterBasis3d(metaclass=abc.ABCMeta):
    """
    Abstract base class for a 3D filter basis.
    """

    def __init__(
        self,
        kernel_shape: Union[int, tuple[int, int, int]],
    ):
        """
        Initializes the basis with a 3D kernel shape.

        Args:
            kernel_shape: The dimensions of the basis function palette.
                          If an int, creates a cubic shape (k, k, k).
        """
        if isinstance(kernel_shape, int):
            kernel_shape = (kernel_shape, kernel_shape, kernel_shape)
        if len(kernel_shape) != 3:
            raise ValueError(
                f"Expected kernel_shape to be a tuple of 3 but got {kernel_shape} instead."
            )

        self.kernel_shape = kernel_shape

    @property
    @abc.abstractmethod
    def kernel_size(self) -> int:
        """
        The total number of basis functions in the palette.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def compute_support_vals(
        self, grid: torch.Tensor, r_cutoff: float, **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the index set that falls into the kernel's spherical support
        and returns both indices and values. This routine is designed for
        sparse evaluations of the filter basis.

        Args:
            grid (torch.Tensor): A tensor of shape [3, D, H, W] representing the
                                 (x, y, z) coordinates of the grid points.
            r_cutoff (float): The radius of the spherical support.

        Returns:
            A tuple containing:
            - iidx (torch.Tensor): A sparse index map of shape [nnz, 4] where each
                                   row is (basis_idx, z_idx, y_idx, x_idx).
            - vals (torch.Tensor): A flat tensor of shape [nnz] containing the
                                   computed basis values.
        """
        raise NotImplementedError


class PiecewiseLinearFilterBasis3d(FilterBasis3d):
    """
    3D Piecewise Linear filter basis on a sphere.
    Tensor-product basis constructed from piecewise linear basis functions
    along radial and angular (θ, φ) directions.

    This basis approximates separable filters in spherical coordinates
    (r, θ, φ) using piecewise linear radial and angular terms.
    """

    def __init__(self, kernel_shape: Union[int, Tuple[int, int, int]]):
        """
        Args:
            kernel_shape: If int, creates cubic shape (k, k, k).
                          Tuple is (nr, ntheta, nphi).
        """
        if isinstance(kernel_shape, int):
            kernel_shape = (kernel_shape, 1, 1)
        elif len(kernel_shape) == 2:
            kernel_shape = (kernel_shape[0], kernel_shape[1], 1)
        elif len(kernel_shape) != 3:
            raise ValueError(
                f"Expected kernel_shape of len 1-3 but got {kernel_shape}."
            )

        super().__init__(kernel_shape=kernel_shape)

    @property
    def kernel_size(self):
        nr, ntheta, nphi = self.kernel_shape
        return nr * ntheta * nphi

    def _compute_collocation_points(self, r_cutoff: float):
        """
        Precompute centers for piecewise linear segments in r, θ, and φ.
        Ensures bins are interior to valid ranges to avoid edge overflows.
        """
        nr, ntheta, nphi = self.kernel_shape
        dr = r_cutoff / (nr + 1)
        dtheta = math.pi / ntheta if ntheta > 1 else math.pi
        dphi = 2 * math.pi / nphi if nphi > 1 else 2 * math.pi

        # Centers of bins shifted inward (avoid including π and −π)
        ir = torch.arange(1, nr + 1) * dr

        # Slightly shift the angular bins to stay within (0, π) and (−π, π)
        itheta = (
            torch.linspace(0.0, math.pi, ntheta + 1, dtype=torch.float32)[:-1]
            + dtheta / 2
        )
        iphi = (
            torch.linspace(-math.pi, math.pi, nphi + 1, dtype=torch.float32)[:-1]
            + dphi / 2
        )

        return ir, itheta, iphi, dr, dtheta, dphi

    def compute_support_vals(
        self,
        r: torch.Tensor,  # shape [...], radial distances
        theta: torch.Tensor,  # shape [...], polar angles
        phi: torch.Tensor,  # shape [...], azimuthal angles
        r_cutoff: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute sparse index/value pairs for a 3D anisotropic piecewise-linear basis.

        Args:
            r, theta, phi : tensors of identical shape (D, H, W) or flattened
            r_cutoff      : radial support limit
        """
        # Flatten into [N] vector
        r_flat = r.reshape(-1)
        theta_flat = theta.reshape(-1)
        phi_flat = phi.reshape(-1)

        nr, ntheta, nphi = self.kernel_shape
        kernel_size = self.kernel_size

        ir, itheta, iphi, dr, dtheta, dphi = self._compute_collocation_points(r_cutoff)

        ir = ir.to(r.device)
        itheta = itheta.to(r.device)
        iphi = iphi.to(r.device)

        k = torch.arange(kernel_size, device=r.device)

        kr = k // (ntheta * nphi)
        ktheta = (k // nphi) % ntheta
        kphi = k % nphi

        # Expand centers to broadcast with r_flat
        cr = ir[kr].unsqueeze(1)
        ctheta = itheta[ktheta].unsqueeze(1)
        cphi = iphi[kphi].unsqueeze(1)

        # Expand spatial points
        r_exp = r_flat.unsqueeze(0)
        theta_exp = theta_flat.unsqueeze(0)
        phi_exp = phi_flat.unsqueeze(0)

        # Compute distances
        dist_r = (r_exp - cr).abs()
        dist_theta = (theta_exp - ctheta).abs()

        # Periodic wrap for phi
        raw_dphi = (phi_exp - cphi).abs()
        dist_phi = torch.minimum(raw_dphi, 2 * math.pi - raw_dphi)

        # Support condition: radial + angular support
        cond = (
            (r_exp <= r_cutoff)
            & (dist_r <= dr)
            & (dist_theta <= dtheta)
            & (dist_phi <= dphi)
        )  # [K, N]

        # iidx has rows [kernel_index, point_index]
        iidx = torch.argwhere(cond)

        if iidx.numel() == 0:
            return iidx, torch.zeros(0, device=r.device)

        # Compute piecewise linear factors for each contributing pair
        dist_r_sel = dist_r[iidx[:, 0], iidx[:, 1]]
        dist_theta_sel = dist_theta[iidx[:, 0], iidx[:, 1]]
        dist_phi_sel = dist_phi[iidx[:, 0], iidx[:, 1]]

        vals_r = 1 - dist_r_sel / dr
        vals_theta = 1 - dist_theta_sel / dtheta
        vals_phi = 1 - dist_phi_sel / dphi

        vals = vals_r * vals_theta * vals_phi

        return iidx, vals


class MorletFilterBasis3d(FilterBasis3d):
    """
    3D Morlet-style filter basis on a sphere. A Hann window is
    multiplied with a Fourier basis in x, y, and z directions.
    """

    def __init__(
        self,
        kernel_shape: Union[int, Tuple[int, int, int]],
    ):
        if isinstance(kernel_shape, tuple) and len(kernel_shape) != 3:
            raise ValueError(
                f"Expected kernel_shape to be a tuple of 3 but got {kernel_shape} instead."
            )
        if isinstance(kernel_shape, int):
            kernel_shape = [kernel_shape, kernel_shape, kernel_shape]
        super().__init__(kernel_shape=kernel_shape)

    @property
    def kernel_size(self):
        """Total number of basis functions."""
        return self.kernel_shape[0] * self.kernel_shape[1] * self.kernel_shape[2]

    def hann_window(self, r: torch.Tensor, width: float = 1.0):
        # anything outside window gets clamped to width, at which the value is 0 (thus not in the support)
        r_clamped = torch.clamp(r, 0, width)
        return torch.cos(0.5 * torch.pi * r_clamped / width) ** 2

    def compute_support_vals(
        self,
        r: torch.Tensor,
        theta: torch.Tensor,
        phi: torch.Tensor,
        r_cutoff: float,
        width: float = 1.0,
        **kwargs,
    ):
        """
        Computes the basis functions on a 3D grid within a spherical support.
        """
        # normalise the radius to the unit ball BEFORE forming the cartesian coordinates,
        # exactly as the 2D MorletFilterBasis does. The Fourier factors below are evaluated
        # at ceil(n/2) * pi * x / width, so x, y, z have to live on [-1, 1]; feeding them in
        # physical units (|x| <= r_cutoff, typically 0.02-0.08) drives every cosine factor to
        # ~1 and every sine factor to ~0, collapsing the basis onto a handful of functions.
        r_normalized = r / r_cutoff
        x = r_normalized * torch.sin(theta) * torch.cos(phi)
        y = r_normalized * torch.sin(theta) * torch.sin(phi)
        z = r_normalized * torch.cos(theta)

        K = self.kernel_size

        ikernel = torch.arange(K, device=r.device).view(-1, 1, 1)

        nkernel = ikernel % self.kernel_shape[2]
        mkernel = (ikernel // self.kernel_shape[2]) % self.kernel_shape[1]
        pkernel = ikernel // (self.kernel_shape[2] * self.kernel_shape[1])

        mask = (r <= r_cutoff).unsqueeze(0).expand(K, *r.shape)

        iidx = torch.argwhere(mask)

        k_idx = iidx[:, 0]
        m_idx = iidx[:, 1]
        n_idx = iidx[:, 2]

        r_sparse = r_normalized[m_idx, n_idx]
        x_sparse = x[m_idx, n_idx]
        y_sparse = y[m_idx, n_idx]
        z_sparse = z[m_idx, n_idx]
        n_sparse = nkernel[k_idx, 0, 0]
        m_sparse = mkernel[k_idx, 0, 0]
        p_sparse = pkernel[k_idx, 0, 0]

        harmonic_x = torch.where(
            n_sparse % 2 == 1,
            torch.sin(torch.ceil(n_sparse / 2) * math.pi * x_sparse / width),
            torch.cos(torch.ceil(n_sparse / 2) * math.pi * x_sparse / width),
        )
        harmonic_y = torch.where(
            m_sparse % 2 == 1,
            torch.sin(torch.ceil(m_sparse / 2) * math.pi * y_sparse / width),
            torch.cos(torch.ceil(m_sparse / 2) * math.pi * y_sparse / width),
        )
        harmonic_z = torch.where(
            p_sparse % 2 == 1,
            torch.sin(torch.ceil(p_sparse / 2) * math.pi * z_sparse / width),
            torch.cos(torch.ceil(p_sparse / 2) * math.pi * z_sparse / width),
        )

        harmonic = harmonic_x * harmonic_y * harmonic_z
        vals = self.hann_window(r_sparse, width=width) * harmonic
        return iidx.T, vals
