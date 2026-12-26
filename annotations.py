"""Non-audio research sources. Never retrieve associated recordings."""

import hashlib
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

ROOT = Path("/content/data")
DJ_REV = "8fb1fe1c91f7c8ac8cfc4dec4ca6ebc13a16efc5"
HASHES = {
    "1_2000.csv": "b07312724c1add58c09849eeee90c5b53cc54b5e4a97ff3e4f9505d5aa2a1b94",
    "2000_2058.csv": "cf13c6f00dde646a71446f0bdb1fbcfc69fa6061a7cafe37c98c95f6d6f93138",
    "features.csv": "362fcef4fedd0c99d871e65cfa99abbb6fcc52fabea597d9e5214eaab0d3285b",
}
SPLITS = ("train", "validation", "test")


def fetch(root=ROOT):
    import os
    import requests

    os.environ["HF_HOME"] = str(root / "hf")
    from huggingface_hub import snapshot_download

    snapshot_download(
        "djmix/transitions",
        revision=DJ_REV,
        repo_type="dataset",
        local_dir=root / "djmix",
        allow_patterns="*.parquet",
        max_workers=3,
    )
    (root / "deam").mkdir(parents=True, exist_ok=True)
    for name in HASHES:
        path = root / "deam" / name
        if not path.exists():
            if name == "features.csv":
                key = "gargibendale/opensmile-features-extracted-from-deam-dataset/opensmile_batch_features_wav.csv"
            else:
                file = (
                    "DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_"
                    + name
                )
                key = (
                    "imsparsh/deam-mediaeval-dataset-emotional-analysis-in-music/"
                    + quote(file, safe="")
                )
            with requests.get(
                "https://api.kaggle.com/v1/datasets/download/" + key,
                stream=True,
                timeout=90,
            ) as r:
                r.raise_for_status()
                with path.open("wb") as out:
                    for part in r.iter_content(1024**2):
                        out.write(part)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[name]:
                raise ValueError(f"Checksum mismatch: {path}")


def split(key):
    bucket = int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16) % 100
    return SPLITS[0 if bucket < 70 else 1 if bucket < 85 else 2]


def deam(root=ROOT):
    cols = ["valence_mean", "arousal_mean"]
    y = pd.concat(
        [
            pd.read_csv(
                root / "deam" / name, skipinitialspace=True, index_col="song_id"
            )[cols]
            for name in HASHES
            if name != "features.csv"
        ],
        verify_integrity=True,
    )
    if not ((y >= 1) & (y <= 9)).all().all():
        raise ValueError("Invalid DEAM ratings")
    return (y - 1) / 8


def transitions(root=ROOT):
    names = ["mix_id", "tran_id"] + [
        f"{col}_{side}"
        for side in ("prev", "next")
        for col in [
            "track_id",
            "mix_cue_in_time",
            "mix_cue_out_time",
            "match_rate",
            "matched_beats",
            "matched_time_track",
            "track_cue_in_time",
            "track_cue_out_time",
        ]
    ]
    df = pd.read_parquet(root / "djmix/data", columns=names)
    if len(df) != 64748 or not df.tran_id.is_unique:
        raise ValueError("Incomplete or duplicated transition data")
    df["seconds"] = df.mix_cue_out_time_prev - df.mix_cue_in_time_next
    ok = (
        (df.track_id_prev != df.track_id_next)
        & (df.match_rate_prev >= 0.6)
        & (df.match_rate_next >= 0.6)
        & (df.mix_cue_in_time_prev < df.mix_cue_in_time_next)
        & (df.mix_cue_out_time_prev < df.mix_cue_out_time_next)
        & df.seconds.between(2, 12)
    )
    valid = df[ok].copy()
    valid["split"] = valid.mix_id.map(split)
    # Quarantine tracks shared across partitions, keeping each mix in a single split.
    memberships = pd.concat(
        [valid.set_index("track_id_" + s)["split"] for s in ("prev", "next")]
    )
    counts = memberships.groupby(level=0).nunique()
    return valid[
        valid.track_id_prev.map(counts).eq(1) & valid.track_id_next.map(counts).eq(1)
    ]


def baseline(root=ROOT):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    y = deam(root)
    x = pd.read_csv(root / "deam/features.csv", index_col="song_id")
    if not x.index.is_unique or set(x.index) != set(y.index):
        raise ValueError("Feature/annotation mismatch")
    x = x.loc[y.index]
    assert not any("valence" in c or "arousal" in c for c in x.columns)
    print("DEAM", x.shape, flush=True)
    mask = y.index.map(split)
    a, b, c = [mask == s for s in SPLITS]
    scaler = StandardScaler().fit(x[a])
    z = scaler.transform(x).clip(-8, 8)
    candidates = []
    for alpha in [100, 1000, 10000]:
        est = Ridge(alpha=alpha).fit(z[a], y.values[a])
        pred = est.predict(z).clip(0, 1)
        candidates.append((np.abs(pred[b] - y.values[b]).mean(), alpha, pred))
    _, alpha, pred = min(candidates, key=lambda v: v[0])
    print("alpha", alpha, "train", sum(a))
    for m in (b, c):
        err = pred[m] - y.values[m]
        print(
            sum(m),
            "MAE",
            np.abs(err).mean(0),
            "bias",
            err.mean(0),
            "median baseline",
            np.abs(y.values[m] - y[a].median().values).mean(0),
        )


if __name__ == "__main__":
    fetch()
    dj = transitions()
    print(dj.groupby("split").seconds.agg(["count", "median"]), flush=True)
    baseline()
