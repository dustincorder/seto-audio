"""CPU reference tasks on published descriptors, independent of ONNX candidates."""

import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from sklearn.ensemble import ExtraTreesClassifier

from annotations import ROOT, SPLITS, transitions
from corpus import metadata
from train import mood_metrics


def descriptors(item):
    digest, name = item.split()
    folder = ROOT / "jamendo"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    url = (
        "https://cdn.freesound.org/mtg-jamendo/autotagging_moodtheme/acousticbrainz/"
        + name
    )
    if not path.exists():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(name)
    records = {}
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.name.endswith(".json"):
                continue
            doc = json.load(archive.extractfile(member))
            row = {}
            for section in ("lowlevel", "rhythm", "tonal"):
                for key, value in doc[section].items():
                    prefix = section + "." + key
                    if isinstance(value, (int, float)):
                        row[prefix] = value
                    elif isinstance(value, dict):
                        for stat in ("mean", "var"):
                            for i, v in enumerate(np.atleast_1d(value.get(stat, []))):
                                row[f"{prefix}.{stat}.{i}"] = float(v)
            records[Path(member.name).stem] = row
    path.unlink()
    print(name, len(records), flush=True)
    return records


def mood_reference():
    hashes = (
        ROOT / "mtg/data/download/autotagging_moodtheme_acousticbrainz_sha256_tars.txt"
    ).read_text()
    features = {}
    with ThreadPoolExecutor(2) as pool:
        for part in pool.map(descriptors, hashes.splitlines()[:12]):
            features.update(part)
    keys = sorted(set.intersection(*(set(x) for x in features.values())))
    data = {}
    for s, tracks in metadata().items():
        rows = [
            (features[Path(p).stem], y)
            for p, y, _ in tracks.values()
            if Path(p).stem in features
        ]
        data[s] = (
            np.array([[v[k] for k in keys] for v, _ in rows]),
            np.array([y for _, y in rows]),
        )
    print("training", data["train"][0].shape, flush=True)
    clf = ExtraTreesClassifier(
        n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=2
    )
    clf.fit(*data["train"])
    for s in SPLITS[1:]:
        x, y = data[s]
        scores = mood_metrics(y, np.stack([p[:, 1] for p in clf.predict_proba(x)], 1))
        print(s, len(x), scores["macro_ap"])
        for name, v in scores["heads"].items():
            print(
                name,
                *(
                    round(v[k], 4) if v[k] is not None else None
                    for k in ("roc", "ap", "ece")
                ),
            )


def dj_reference(df):
    for s in SPLITS:
        part = df[df.split == s]
        rates = {}
        for side in ("prev", "next"):
            for key, beats, t in part[
                [
                    "track_id_" + side,
                    "matched_beats_" + side,
                    "matched_time_track_" + side,
                ]
            ].values:
                if t > 0:
                    rates.setdefault(key, []).append(60 * beats / t)
        bpm = {key: np.median(vals) for key, vals in rates.items()}
        known = part.groupby("track_id_prev").track_id_next.agg(set)
        candidates = sorted(set(part.track_id_next) & set(bpm))
        ranks = []
        rng = np.random.default_rng(42)
        for a, b in part[["track_id_prev", "track_id_next"]].values:
            if a not in bpm or b not in bpm:
                continue
            neg = [k for k in candidates if k != a and k not in known[a]]
            if len(neg) < 5:
                continue
            rivals = rng.choice(neg, 5, replace=False)
            ranks.append(
                1 + sum(abs(bpm[a] - bpm[k]) <= abs(bpm[a] - bpm[b]) for k in rivals)
            )
        r = np.array(ranks)
        print(s, len(r), np.mean((r <= 5) / np.log2(1 + r)), np.mean(1 / r), flush=True)


if __name__ == "__main__":
    dj_reference(transitions())
    mood_reference()
