"""Join direct DEAM labels and DJ overlaps to authorized feature caches."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from annotations import deam, split, transitions
from corpus import DATA
from seto import SPEC


def attach(data):
    labels = deam()
    for key, row in labels.iterrows():
        path = DATA / "deam/features" / f"{key}.npz"
        if path.is_file():
            data[split(key)].items.append(
                (f"deam/{key}", path, [*row, *([float("nan")] * 8)], set())
            )
    df = transitions()

    def available(key):
        if "/" in key or "\\" in key:
            raise ValueError("Invalid DJ track id")
        return (DATA / "djmix/features" / f"{key}.npz").is_file()

    df = df[df.track_id_prev.map(available) & df.track_id_next.map(available)]
    for name, tracks in data.items():
        tracks.dj = df[df.split == name]
        if tracks.dj.empty or not any(k.startswith("deam/") for k, *_ in tracks.items):
            raise ValueError(f"{name} requires DEAM and DJ Mix feature caches")


def encoder_loss(p, y):
    direct = torch.isnan(y[:, 2])
    loss = p.new_zeros(())
    if (~direct).any():
        tags = p[~direct, :, 2:]
        loss = F.binary_cross_entropy(tags, y[~direct, None, 2:].expand_as(tags))
    if direct.any():
        loss = loss + F.mse_loss(p[direct, :, :2].mean(1), y[direct, :2])
    return loss


@torch.no_grad()
def dj_groups(df, encode, root=DATA / "djmix/features"):
    cache = {}
    for key in sorted(set(df.track_id_prev) | set(df.track_id_next)):
        with np.load(root / f"{key}.npz") as f:
            if str(f["spec"]) != str(SPEC):
                raise ValueError(key)
            z = torch.cat(
                [encode(b)[0].cpu() for b in torch.from_numpy(f["x"]).split(16)]
            )
            cache[key] = (z[-1], z[0], F.normalize(z.mean(0), dim=0), f["dsp"])
    known = df.groupby("track_id_prev").track_id_next.agg(set)
    pool = sorted(set(df.track_id_next))
    groups = []
    for row in df.itertuples():
        a, b = row.track_id_prev, row.track_id_next
        out, _, full, dsp = cache[a]
        bpm, key, db, _, risk = dsp[1]
        rivals = [k for k in pool if k != a and k not in known[a]]
        if len(rivals) < 5:
            continue
        rivals.sort(key=lambda k: abs(cache[k][3][0, 0] - bpm))
        targets = []
        candidates = [b, *rivals[:5]]
        for k in candidates:
            tempo, pitch, level, _, mid = cache[k][3][0]
            shift = (pitch + 3 * (pitch >= 12) - key - 3 * (key >= 12)) % 12
            targets.append(
                [
                    abs(bpm - tempo) / max(bpm, 1),
                    shift in (0, 5, 7),
                    abs(db - level),
                    risk,
                    mid,
                    k == b,
                    row.seconds if k == b else 0,
                    -1,
                    full @ cache[k][2],
                ]
            )
        groups.append(
            (
                out.expand(6, -1),
                torch.stack([cache[k][1] for k in candidates]),
                torch.Tensor(targets),
            )
        )
    if not groups:
        raise ValueError("No complete DJ ranking groups")
    return TensorDataset(*(torch.stack(t) for t in zip(*groups)))
