import json

import numpy as np
import torch
from torch.utils.data import TensorDataset

import train
from pack import smoke
from seto import SPEC, Encoder, MixScorer


def test_exports(tmp_path):
    smoke(tmp_path)


def test_metrics():
    y = np.tile([[0.0], [1.0]], (1, 10))
    result = train.mood_metrics(y, y)
    assert result["macro_ap"] == 1
    assert result["heads"]["happy"]["ece"] == 0
    assert train.ranking(torch.ones(1, 6))["ndcg5"] == 0


def test_resume(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(7)
    x = torch.randn(2, 3, 1, 32, 32)
    y = torch.tensor([[0.0] * 10, [1.0] * 10])
    data = dict.fromkeys(train.SPLITS, TensorDataset(x, y))

    def fit(stage, model, data, epochs):
        return train.fit(stage, model, data, epochs, tmp_path, "fixture", "cpu")

    fit("encoder", Encoder(), data, 1)
    encoder = fit("encoder", Encoder(), data, 2)
    assert torch.load(tmp_path / "last.pt", weights_only=True)["step"] == 2
    inputs = torch.randn(2, 6, SPEC["embedding_dim"])
    targets = torch.zeros(2, 6, 9)
    targets[:, 0, 5] = 1
    targets[:, :, 6] = 2
    pairs = dict.fromkeys(train.SPLITS, TensorDataset(inputs, inputs, targets))
    fit("mix", MixScorer(), pairs, 1)
    fit("mix", MixScorer(), pairs, 2)
    resumed = fit("encoder", Encoder(), data, 2)
    for a, b in zip(encoder.parameters(), resumed.parameters()):
        torch.testing.assert_close(a, b)
    assert sorted(p.name for p in tmp_path.glob("*.pt")) == ["best.pt", "last.pt"]
    assert json.loads((tmp_path / "mix.json").read_text())["groups"] == 2


def test_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "DATA", tmp_path)
    (tmp_path / "features").mkdir()
    tracks = {}
    for i in range(7):
        tracks[str(i)] = ("", [1] * 10, {"fixture"})
        stats = [100 if i < 2 else 160, 0, -10, 0.1, 0.2]
        np.savez(
            tmp_path / "features" / f"{i}.npz",
            x=np.eye(3, dtype=np.float32),
            spec=str(SPEC),
            core=1,
            dsp=[stats, stats],
        )
    groups = train.pairs(train.Tracks(tracks), lambda x: (x, None))
    assert len(groups) == 2
    assert groups[0][2][:, 5].tolist() == [1, 0, 0, 0, 0, 0]


def test_comparison(tmp_path, monkeypatch):
    from pack import compare

    monkeypatch.setattr(train, "DATA", tmp_path)
    (tmp_path / "features").mkdir()
    tracks = {}
    rng = np.random.default_rng(42)
    for i in range(7):
        tracks[str(i)] = ("", [int(i < 2)] * 10, {"fixture"})
        stats = [100 if i < 2 else 160, 0, -10, 0.1, 0.2]
        np.savez(
            tmp_path / "features" / f"{i}.npz",
            x=rng.normal(size=(3, 1, 96, 501)).astype("float32"),
            spec=str(SPEC),
            core=1,
            dsp=[stats, stats],
        )
    enc = Encoder().eval()
    ds = train.Tracks(tracks)
    groups = train.pairs(ds, enc)
    report = compare(
        enc,
        MixScorer(),
        dict.fromkeys(train.SPLITS, ds),
        dict.fromkeys(train.SPLITS, groups),
        tmp_path,
    )
    assert report["int8"]["test"]["mix"]["groups"] == 2
    assert "macro_ap" in report["fp16"]["validation"]["drop"]


def test_annotations_only_fails_before_drive(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(train, "DATA", tmp_path)
    monkeypatch.setattr(train, "DRIVE", tmp_path / "drive")
    monkeypatch.setattr(train, "metadata", lambda: {s: {s: None} for s in train.SPLITS})
    (tmp_path / "deam").mkdir()
    (tmp_path / "deam/features.csv").touch()
    with pytest.raises(ValueError, match="Missing 16 kHz") as e:
        train.run()
    for path in (
        "features/<track_id>",
        "deam/features/<song_id>",
        "djmix/features/<track_id>",
    ):
        assert path in str(e.value)
    assert not train.DRIVE.exists()


def test_low_bitrate_path(tmp_path, monkeypatch):
    import corpus

    monkeypatch.setattr(corpus, "DATA", tmp_path)
    monkeypatch.setattr(
        corpus, "metadata", lambda: {"train": {"track_1": ("01/1.mp3", [], set())}}
    )
    path = tmp_path / "audio/01/1.mp3"
    path.parent.mkdir(parents=True)
    low = path.with_suffix(".low.mp3")
    low.touch()
    assert list(corpus.sources()) == [(low, tmp_path / "features/track_1.npz")]
    path.touch()
    assert next(corpus.sources())[0] == path


def test_mtg_all_ten_heads():
    logits = torch.zeros(6, 10, requires_grad=True)
    x = torch.zeros(2, 3, 1, 1, 1)
    y = torch.zeros(2, 10)
    loss, _ = train.batch_step(
        lambda batch: (None, logits.sigmoid()), (x, y), "encoder", "cpu", mtg_only=True
    )
    loss.backward()
    assert (logits.grad > 0).all()
