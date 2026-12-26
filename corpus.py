"""MTG split 0 metadata and local, authorized audio inputs."""

import csv
from pathlib import Path

import numpy as np
import torch

from seto import SPEC, Features

DATA = Path("/content/data")
SPLITS = ("train", "validation", "test")
TAGS = {
    "valence": "positive happy uplifting hopeful fun",
    "arousal": "fast powerful energetic action sport",
    "happy": "happy",
    "sad": "sad melancholic",
    "relaxed": "relaxing calm soft",
    "aggressive": "heavy powerful action",
    "danceable": "groovy party upbeat",
    "energetic": "energetic",
    "atmospheric": "soundscape space dream nature",
    "focused": "meditative background",
}


def rows(path):
    with path.open() as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        yield from reader


def metadata(root=DATA / "mtg/data"):
    assert list(TAGS) == SPEC["moods"]
    seen, paths, result = set(), set(), {}
    genres = {
        r[0]: {t[8:] for t in r[5:] if t.startswith("genre---")}
        for r in rows(root / "raw_30s.tsv")
    }
    for split in SPLITS:
        tracks = {}
        for key, artist, album, path, duration, *tags in rows(
            root / f"splits/split-0/autotagging_moodtheme-{split}.tsv"
        ):
            if key in seen or path in paths:
                raise ValueError(f"Duplicate track {key} {path}")
            seen.add(key)
            paths.add(path)
            tags = {t.removeprefix("mood/theme---") for t in tags}
            labels = [
                int(bool(tags.intersection(group.split()))) for group in TAGS.values()
            ]
            tracks[key] = (path, labels, genres.get(key, set()))
        result[split] = tracks
    return result


def describe(audio):
    import librosa

    sr = SPEC["sample_rate"]
    bpm = librosa.feature.tempo(y=audio, sr=sr)[0]
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr).mean(1)
    profiles = np.array(
        [
            [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
            [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
        ]
    )
    keys = [np.roll(p, i) for p in profiles for i in range(12)]
    key = np.argmax(np.corrcoef([chroma, *keys])[0, 1:])
    rms = librosa.feature.rms(y=audio)[0]
    spectrum = np.abs(np.fft.rfft(audio)) ** 2
    hz = np.fft.rfftfreq(len(audio), 1 / sr)
    mid = spectrum[(hz >= 300) & (hz <= 3400)].sum() / (spectrum.sum() + 1e-10)
    return [
        bpm,
        key,
        20 * np.log10(rms.mean() + 1e-6),
        rms.std() / (rms.mean() + 1e-6),
        mid,
    ]


def extract(resume=False, reverse=False):
    import librosa

    device = "cuda" if torch.cuda.is_available() else "cpu"
    frontend = Features().to(device)
    sr = SPEC["sample_rate"]
    n = sr * SPEC["window_seconds"]
    written = short = 0
    paths = list(sources())
    for src, dst in (reversed(paths) if reverse else paths):
        if not src.is_file():
            continue
        if resume and dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
            with np.load(dst) as cached:
                if str(cached["spec"]) == str(SPEC):
                    continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        audio, _ = librosa.load(src, sr=sr, mono=True)
        if len(audio) < 3 * n:
            short += 1
            continue
        starts = sorted(
            set(
                [
                    0,
                    (len(audio) - n) // 2,
                    len(audio) - n,
                    *range(0, len(audio) - n + 1, n),
                ]
            )
        )
        windows = np.stack([audio[i : i + n] for i in starts])
        features = torch.cat(
            [
                frontend(batch.to(device)).cpu()
                for batch in torch.from_numpy(windows).split(32)
            ]
        ).numpy()
        temp = dst.with_suffix(".reverse.tmp.npz" if reverse else ".tmp.npz")
        np.savez(
            temp,
            x=features,
            core=starts.index((len(audio) - n) // 2),
            dsp=[describe(windows[i]) for i in (0, -1)],
            spec=str(SPEC),
        )
        temp.replace(dst)
        written += 1
        if written % 50 == 0 or written == 1:
            print("extracted", written, flush=True)
    print(
        f"Features written: {written}. Recordings shorter than {3 * n / sr:g}s: {short}."
    )


def sources():
    for tracks in metadata().values():
        for key, (path, _, _) in tracks.items():
            src = DATA / "audio" / path
            if src.suffix == ".mp3" and not src.is_file():
                src = src.with_suffix(".low.mp3")
            yield src, DATA / "features" / f"{key}.npz"
    for name in ("deam", "djmix"):
        for path in (DATA / name / "audio").glob("*"):
            if path.suffix.lower() in {".mp3", ".wav", ".flac", ".ogg", ".m4a"}:
                yield path, DATA / name / "features" / f"{path.stem}.npz"


if __name__ == "__main__":
    for split, tracks in metadata().items():
        print(split, len(tracks), np.sum([t[1] for t in tracks.values()], axis=0))
