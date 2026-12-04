import torch

from e2e_pelvis.tcn import MarkerCorrectionTCN, load_model, save_model

ARCH = {'hidden_dim': 8, 'num_layers': 3, 'kernel_size': 3, 'dropout': 0.0}


def _model():
    torch.manual_seed(0)
    return MarkerCorrectionTCN(14, **ARCH).eval()


def _inputs(frames=120):
    features = torch.randn(1, frames, 14, generator=torch.Generator().manual_seed(1))
    heading = torch.tensor([1.0, 0.0]).expand(1, frames, 2)
    return features, heading


def test_causal():
    model = _model()
    features, heading = _inputs()
    changed = features.clone()
    changed[:, 80:] += 1.0
    with torch.no_grad():
        a, b = model(features, heading), model(changed, heading)
    assert torch.allclose(a[:, :80], b[:, :80], atol=1e-6)
    assert not torch.allclose(a[:, 80:], b[:, 80:], atol=1e-6)


def test_receptive_field():
    model = _model()
    assert model.receptive_field == 29
    features, heading = _inputs()
    changed = features.clone()
    changed[:, 50] += 1.0
    with torch.no_grad():
        diff = (model(features, heading) - model(changed, heading)).abs().amax(dim=(0, 2))
    last = 50 + model.receptive_field - 1
    assert diff[last] > 0
    assert diff[last + 1:].max() < 1e-6


def test_heading_rotation():
    model = _model()
    features, forward = _inputs()
    left = torch.tensor([0.0, 1.0]).expand_as(forward)      # psi = 90 deg
    with torch.no_grad():
        d0 = model(features, forward).reshape(1, -1, 4, 3)
        d90 = model(features, left).reshape(1, -1, 4, 3)
    # Ry(90 deg) maps (x, y, z) to (z, y, -x)
    assert torch.allclose(d90[..., 0], d0[..., 2], atol=1e-6)
    assert torch.allclose(d90[..., 1], d0[..., 1], atol=1e-6)
    assert torch.allclose(d90[..., 2], -d0[..., 0], atol=1e-6)


def test_save_load(tmp_path):
    model = _model()
    mean, std = torch.zeros(14).numpy(), torch.ones(14).numpy()
    save_model(tmp_path / 'w.pt', model, ARCH, 'residual_knee', mean, std)
    loaded, weights = load_model(tmp_path / 'w.pt')
    features, heading = _inputs()
    with torch.no_grad():
        assert torch.equal(loaded(features, heading), model(features, heading))
    assert weights['feature_set'] == 'residual_knee' and weights['feature_mean'].shape == (14,)
