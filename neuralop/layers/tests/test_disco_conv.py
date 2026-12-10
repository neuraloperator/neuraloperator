import pytest
import torch

# Skip tests if torch_harmonics is not installed
try:
    import torch_harmonics
except ModuleNotFoundError:
    pytest.skip(
        "Skipping because torch_harmonics is not installed", allow_module_level=True
    )

from ..discrete_continuous_convolution import (
    DiscreteContinuousConv2d,
    DiscreteContinuousConvTranspose2d,
    EquidistantDiscreteContinuousConv2d,
    EquidistantDiscreteContinuousConvTranspose2d,
)

from ..embeddings import regular_grid_2d

# global params
batch_size = 4
in_channels = 6
out_channels = 3
side_length_in = 64
side_length_out = 48

device = "cuda" if torch.backends.cuda.is_built() else "cpu"


@pytest.mark.parametrize(
    "conv_type", [DiscreteContinuousConv2d, DiscreteContinuousConvTranspose2d]
)
@pytest.mark.parametrize("groups", [1, 3])
@pytest.mark.parametrize("basis_type", ["piecewise_linear", "morlet", "zernike"])
def test_regular_disco_conv2d(conv_type, groups, basis_type):
    # create regular grids of in and output coords
    grid_in = torch.stack(
        regular_grid_2d(spatial_dims=[side_length_in, side_length_in])
    )
    grid_out = torch.stack(
        regular_grid_2d(spatial_dims=[side_length_out, side_length_out])
    )

    # reshape grids to point clouds (channels, n_pts)
    grid_in = grid_in.view(2, -1)
    grid_out = grid_out.view(2, -1)

    # quad weights: one weight per point
    quadrature_weights = torch.randn(grid_in.shape[1])

    conv_layer = conv_type(
        in_channels=in_channels,
        out_channels=out_channels,
        basis_type=basis_type,
        grid_in=grid_in,
        grid_out=grid_out,
        kernel_shape=3,
        quadrature_weights=quadrature_weights,
        groups=groups,
    )

    # start with a grid, pass to forward as a point cloud
    x = torch.randn(batch_size, in_channels, side_length_in, side_length_in)
    x = x.reshape(batch_size, in_channels, -1)

    res = conv_layer(x)
    assert res.shape == (batch_size, out_channels, side_length_out**2)


@pytest.mark.parametrize(
    "conv_type",
    [EquidistantDiscreteContinuousConv2d, EquidistantDiscreteContinuousConvTranspose2d],
)
@pytest.mark.parametrize("groups", [1, 3])
@pytest.mark.parametrize("basis_type", ["piecewise_linear", "morlet", "zernike"])
def test_equidistant_disco_conv2d(conv_type, groups, basis_type):
    in_shape = (side_length_in, side_length_in)
    if conv_type == EquidistantDiscreteContinuousConv2d:
        out_shape = (side_length_in // 2, side_length_in // 2)
    else:
        out_shape = (side_length_in * 2, side_length_in * 2)

    conv_layer = conv_type(
        in_channels=in_channels,
        out_channels=out_channels,
        in_shape=in_shape,
        out_shape=out_shape,
        basis_type=basis_type,
        kernel_shape=3,
        groups=groups,
    )

    # start with a grid, pass to forward as a grid
    x = torch.randn(batch_size, in_channels, *in_shape)

    res = conv_layer(x)
    assert res.shape == (batch_size, out_channels, *out_shape)


@pytest.mark.parametrize("kernel_shape", [[2, 4], [3, 3], [3, 4]])
def test_equidistant_disco_conv2d_periodic_shift_equivariance(kernel_shape):
    """With periodic=True the layer must commute with circular shifts of the grid."""
    n = 32
    conv = EquidistantDiscreteContinuousConv2d(
        1,
        1,
        (n, n),
        (n, n),
        kernel_shape,
        periodic=True,
        bias=False,
        radius_cutoff=3 * 2 / n,
    )
    torch.manual_seed(0)
    conv.weight.data.normal_()
    x = torch.randn(1, 1, n, n)
    y = conv(x)
    for shift in (1, 5, 11):
        y_shifted = conv(torch.roll(x, shifts=(shift, shift), dims=(2, 3)))
        torch.testing.assert_close(
            y_shifted,
            torch.roll(y, shifts=(shift, shift), dims=(2, 3)),
            atol=1e-5,
            rtol=1e-5,
        )
