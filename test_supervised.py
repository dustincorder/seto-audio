import numpy as np
import pandas as pd
import torch

from seto import SPEC
from supervised import dj_groups, encoder_loss
from train import mood_metrics


def test_direct_targets():
    p = torch.full((3, 3, 10), 0.5, requires_grad=True)
    y = torch.tensor([[0.0] * 10, [1.0] * 10, [0.2, 0.7] + [float("nan")] * 8])
    encoder_loss(p, y).backward()
    assert p.grad[:2, :, :2].count_nonzero() == 0
    assert p.grad[2, :, 2:].count_nonzero() == 0
    assert p.grad[2, :, :2].count_nonzero() == 6
    report = mood_metrics(y.numpy(), p.detach().mean(1).numpy())
    assert len(report["heads"]) == 8
    np.testing.assert_allclose(report["deam_mae"], [0.3, 0.2], atol=1e-6)


def test_dj_durations(tmp_path):
    df = pd.DataFrame(
        {
            "track_id_prev": list("abcdef"),
            "track_id_next": list("ghijkl"),
            "seconds": range(3, 9),
        }
    )
    for k in "abcdefghijkl":
        np.savez(
            tmp_path / f"{k}.npz",
            x=np.eye(3, dtype=np.float32),
            spec=str(SPEC),
            dsp=[[100, 1, -10, 0.2, 0.3]] * 2,
        )
    groups = dj_groups(df, lambda x: (x, None), tmp_path)
    assert len(groups) == 6
    assert groups.tensors[2][:, 0, 6].tolist() == list(range(3, 9))
    assert groups.tensors[2][:, 1:, 5:7].count_nonzero() == 0
    assert (groups.tensors[2][:, :, 7] == -1).all()
