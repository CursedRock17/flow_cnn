"""Training changes must preserve camera samples and pose-derived velocity labels."""

import hashlib

import numpy as np
import pytest
import torch

from flow_cnn.data import flight_pairs
from flow_cnn.train import dataset


def recording(path, height=1.5, seed=1):
    times = np.arange(8) * 0.05
    images = np.stack(
        [np.roll(np.indices((64, 64)).sum(0) % 2 * 255, i, axis=0) for i in range(8)]
    ).astype(np.uint8)
    poses = np.array([[t, 0, height, 0, 0, 0, 1] for t in times])
    np.savez(
        path,
        images=images,
        image_times=times,
        truth_times=times,
        poses=poses,
        seed=seed,
    )


def test_height_override_changes_selection_not_pixels_or_labels(tmp_path):
    file = tmp_path / "high.npz"
    recording(file, height=4)
    before = hashlib.sha256(file.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="no synchronized"):
        flight_pairs(file)
    images, labels, _, _ = flight_pairs(file, height_range=(0.3, 5.2))
    with np.load(file) as raw:
        np.testing.assert_array_equal(images[0], raw["images"][[0, 2]])
    np.testing.assert_allclose(labels, np.tile([1, 0], (6, 1)))
    assert hashlib.sha256(file.read_bytes()).hexdigest() == before


def test_streamed_batches_match_legacy_pairs_and_report_empty_flights(tmp_path):
    file, low = tmp_path / "flight.npz", tmp_path / "low.npz"
    recording(file)
    recording(low, height=0.45, seed=2)
    images, labels, _, _ = flight_pairs(file)
    data = dataset([file, low])
    assert data.flight_counts == {str(file): 6, str(low): 0}
    assert len(data) == 6
    batches = list(torch.utils.data.DataLoader(data, batch_size=2))
    np.testing.assert_array_equal(
        torch.cat([x for x, _ in batches]), images.astype(np.float32) / 255
    )
    np.testing.assert_array_equal(torch.cat([y for _, y in batches]), labels)
    assert not hasattr(data, "tensors")


@pytest.mark.parametrize("bounds", [(2, 1), (1, 1), (float("nan"), 3), (-1, 2)])
def test_invalid_height_bounds_are_rejected(tmp_path, bounds):
    file = tmp_path / "flight.npz"
    recording(file)
    with pytest.raises(ValueError, match="height"):
        flight_pairs(file, height_range=bounds)


def test_training_checkpoint_and_evaluation_share_height_selection(tmp_path):
    import argparse
    import json
    from flow_cnn.train import main
    from flow_cnn.evaluate import evaluate

    train, val, test = [tmp_path / f"{s}.npz" for s in ("train", "val", "test")]
    for seed, path in enumerate((train, val, test)):
        recording(path, height=4, seed=seed)
        # The recorded-observer field is optional for training, but used by evaluation.
        with np.load(path) as raw:
            data = dict(raw)
        np.savez(path, **data, predictions=np.empty((0, 5)))
    output = tmp_path / "training"
    main(
        argparse.Namespace(
            output=str(output),
            train=[str(train)],
            val=[str(val)],
            epochs=1,
            architecture="attention",
            min_height=0.3,
            max_height=5.2,
        )
    )
    ckpt = torch.load(output / "model.pt", weights_only=True)
    assert ckpt["height_range_m"] == [0.3, 5.2]
    assert "height_m" not in ckpt
    evaluate(
        argparse.Namespace(
            checkpoint=str(output / "model.pt"),
            flight=str(test),
            output=str(tmp_path / "evaluation"),
            live=False,
        )
    )
    report = json.loads((tmp_path / "evaluation/report.json").read_text())
    assert report["eligible_pairs"] == report["evaluated_pairs"] == 6
    assert list((output / "tensorboard").glob("events.*"))


def test_preloaded_split_matches_streamed_pairs(tmp_path):
    # The GPU path must feed the same pixels and labels as the streaming path.
    from flow_cnn.train import PreloadedSplit, batches, predict

    file, low = tmp_path / "flight.npz", tmp_path / "low.npz"
    recording(file)
    recording(low, height=0.45, seed=2)
    images, labels, _, _ = flight_pairs(file)
    data = PreloadedSplit([file, low], (1.2, 2.0))
    assert data.flight_counts == {str(file): 6, str(low): 0}
    x, y = zip(*batches(data, "cpu", batch_size=4))
    np.testing.assert_array_equal(torch.cat(x), images.astype(np.float32) / 255)
    np.testing.assert_array_equal(torch.cat(y), labels)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(2 * 64 * 64, 2))
    np.testing.assert_allclose(
        predict(model, data), predict(model, dataset([file, low])), rtol=1e-6
    )


def test_augment_keeps_range_and_leaves_some_pairs_untouched():
    from flow_cnn.train import augment

    x = torch.rand(256, 2, 64, 64)
    out = augment(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and 0 <= out.min() and out.max() <= 1
    unchanged = (out == x).flatten(1).all(dim=1)
    assert 0.3 < unchanged.float().mean() < 0.7
