"""Saved observer checkpoints preserve image-only predictions."""

import torch

from flow_cnn.model import VelocityCNN, load_model


def test_save_load_preserves_predictions(tmp_path):
    # A checkpoint should rebuild a model that gives the same predictions.
    torch.set_num_threads(1)
    model = VelocityCNN().eval()
    x = torch.rand(3, 2, 64, 64)
    p = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict(), "pair_dt": 0.1, "image_size": 64}, p)
    with torch.inference_mode():
        expected, actual = model(x), load_model(p)(x)
    assert actual.shape == (3, 2)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


def test_attention_checkpoint_preserves_predictions_and_trains(tmp_path):
    # Check that attention learns and that its checkpoint reloads correctly.
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = VelocityCNN(attention=True)
    x = torch.rand(3, 2, 64, 64)
    loss = (model(x) - torch.tensor([[-0.2, 0.3]])).square().mean()
    loss.backward()
    assert model.attention.in_proj_weight.grad.abs().sum() > 0
    p = tmp_path / "attention.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "pair_dt": 0.1,
            "image_size": 64,
            "architecture": "attention",
        },
        p,
    )
    model.eval()
    with torch.inference_mode():
        expected, actual = model(x), load_model(p)(x)
    assert actual.shape == (3, 2)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


def test_unknown_architecture_is_rejected(tmp_path):
    # Reject checkpoint metadata that does not name a supported model variant.
    import pytest

    p = tmp_path / "unknown.pt"
    torch.save(
        {
            "state_dict": VelocityCNN().state_dict(),
            "pair_dt": 0.1,
            "image_size": 64,
            "architecture": "unknown",
        },
        p,
    )
    with pytest.raises(ValueError, match="architecture"):
        load_model(p)
