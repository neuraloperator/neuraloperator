import torch
from ..codano import CODANO, _irfftn_from_modes
import pytest


@pytest.mark.parametrize("hidden_variable_codimension", [1, 2])
@pytest.mark.parametrize("lifting_channels", [2, None])
@pytest.mark.parametrize("use_positional_encoding", [True, False])
@pytest.mark.parametrize("n_variables", [3, 4])
@pytest.mark.parametrize("positional_encoding_dim", [4, 8])
@pytest.mark.parametrize("positional_encoding_modes", [[8, 8], [16, 16]])
@pytest.mark.parametrize("static_channel_dim", [0, 2])
@pytest.mark.parametrize("use_cls_token", [True, False])
def test_CODANO(
    hidden_variable_codimension,
    lifting_channels,
    use_positional_encoding,
    n_variables,
    positional_encoding_dim,
    positional_encoding_modes,
    static_channel_dim,
    use_cls_token,
):
    output_variable_codimension = 1
    n_layers = 5
    n_heads = [2] * n_layers
    n_modes = [[16, 16]] * n_layers
    attention_scalings = [0.5] * n_layers
    scalings = [[1, 1], [0.5, 0.5], [1, 1], [2, 2], [1, 1]]
    use_horizontal_skip_connection = True
    horizontal_skips_map = {3: 1, 4: 0}
    if use_positional_encoding:
        variable_ids = ["a" * (i + 1) for i in range(n_variables)]
    else:
        variable_ids = None

    model = CODANO(
        output_variable_codimension=output_variable_codimension,
        hidden_variable_codimension=hidden_variable_codimension,
        lifting_channels=lifting_channels,
        use_positional_encoding=use_positional_encoding,
        positional_encoding_dim=positional_encoding_dim,
        positional_encoding_modes=positional_encoding_modes,
        use_horizontal_skip_connection=use_horizontal_skip_connection,
        static_channel_dim=static_channel_dim,
        horizontal_skips_map=horizontal_skips_map,
        variable_ids=variable_ids,
        n_layers=n_layers,
        n_heads=n_heads,
        n_modes=n_modes,
        attention_scaling_factors=attention_scalings,
        per_layer_scaling_factors=scalings,
        enable_cls_token=use_cls_token,
    )

    in_data = torch.randn(2, n_variables, 16, 16)

    if static_channel_dim > 0:
        static_channels = torch.randn(2, static_channel_dim, 16, 16)
    else:
        static_channels = None

    # Test forward pass
    out = model(in_data, static_channels, variable_ids)

    # Check output size
    assert list(out.shape) == [2, n_variables, 16, 16]

    # test different resolutions
    # also different sets of variables

    new_n_var = n_variables // 2
    if use_positional_encoding:
        input_var_ids = variable_ids[:new_n_var]
    else:
        input_var_ids = None

    in_data = torch.randn(2, new_n_var, 32, 32)
    if static_channel_dim > 0:
        static_channels = torch.randn(2, static_channel_dim, 32, 32)
    else:
        static_channels = None

    out = model(in_data, static_channels, input_var_ids)
    assert list(out.shape) == [2, new_n_var, 32, 32]

    # Test backward pass
    out.sum().backward()

    # testing for new varibales
    if use_positional_encoding:
        model._extend_positional_encoding("T")
        input_var_ids = input_var_ids + ["T"]

    in_data = torch.randn(2, new_n_var + 1, 32, 32)
    out = model(in_data, static_channels, input_var_ids)
    assert list(out.shape) == [2, new_n_var + 1, 32, 32]


@pytest.mark.parametrize(
    "modes,shape",
    [((5,), (32,)), ((8, 4), (32, 32)), ((16, 9), (33, 32)), ((6, 6, 3), (16, 16, 15))],
)
def test_irfftn_from_modes_matches_reference_on_cpu(modes, shape):
    """On CPU the Hermitian-enforcing path must equal torch.fft.irfftn exactly."""
    torch.manual_seed(0)
    c = torch.randn(1, 8, *modes, dtype=torch.cfloat)
    torch.testing.assert_close(
        _irfftn_from_modes(c, shape, True),
        torch.fft.irfftn(c, s=shape),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuFFT behaviour needs a GPU")
@pytest.mark.parametrize("batch", [1, 4])
def test_irfftn_from_modes_gpu_matches_cpu(batch):
    """cuFFT's C2R on non-Hermitian input depends on the number of batched transforms
    (e.g. batch=4, 8 channels, 128x128 differs from CPU by ~19%). The Hermitian-enforcing
    path must match the CPU reference regardless of batch layout."""
    torch.manual_seed(0)
    c = torch.randn(batch, 8, 16, 8, dtype=torch.cfloat)
    ref = _irfftn_from_modes(c, (128, 128), True)
    out = _irfftn_from_modes(c.cuda(), (128, 128), True).cpu()
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_codano_does_not_modify_positional_encoding_modes():
    modes = [8, 8]
    CODANO(
        use_positional_encoding=True,
        positional_encoding_dim=4,
        positional_encoding_modes=modes,
        variable_ids=["a", "b"],
        n_layers=2,
        n_heads=[1, 1],
        n_modes=[[8, 8], [8, 8]],
        attention_scaling_factors=[1, 1],
        per_layer_scaling_factors=[[1, 1], [1, 1]],
    )
    assert modes == [8, 8]
