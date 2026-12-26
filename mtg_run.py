"""Research run on staged MTG audio. Artifacts stay on the Colab VM."""

import json
import shutil
from pathlib import Path

import torch

from corpus import DATA, SPEC, sources
from pack import ENC, MIX, compare
from train import DRIVE, run

LICENSE = {
    "license": "LicenseRef-Seto-MTG-Research",
    "licenseUrl": "https://github.com/MTG/mtg-jamendo-dataset#license",
    "licenseNote": (
        "Private non-commercial research candidate. MTG-Jamendo metadata CC BY-NC-SA 4.0, "
        "recording licenses vary. No distribution or product integration rights granted. "
        "Review rights and obtain permission from Jamendo before integration."
    ),
}


def check_inputs():
    """Never start a resumable experiment with a partially extracted split."""
    missing = []
    staged = set()
    for src, dst in sources():
        if dst.parent != DATA / "features" or not src.is_file():
            continue
        if not dst.is_file():
            # Match the extraction threshold using actual decoded samples.
            import librosa

            audio, _ = librosa.load(src, sr=SPEC["sample_rate"], mono=True)
            seconds = len(audio) / SPEC["sample_rate"]
            if seconds < 3 * SPEC["window_seconds"]:
                print("Excluded short track", dst.stem, seconds, flush=True)
                continue
        staged.add(dst.stem)
        if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
            missing.append(dst.stem)
    if missing:
        raise RuntimeError(f"{len(missing)} uncached MTG tracks, e.g. {missing[:3]}")
    if staged:
        available = {p.stem for p in (DATA / "features").glob("track_*.npz")}
        if available != staged:
            raise RuntimeError(
                "Cache contains additional tracks. Check the experiment inputs."
            )
    print("MTG cached tracks", len(staged), flush=True)


def experiment(encoder_epochs=12, mix_epochs=20):
    check_inputs()
    torch.set_num_threads(2)
    models = run(encoder_epochs, mix_epochs, mtg_only=True)
    export_dir = DATA / "exports"
    metrics = json.loads((DATA / "metrics.json").read_text())
    best = torch.load(DRIVE / "best.pt", map_location="cpu", weights_only=True)
    metrics["training"].update(
        encoder_epoch=best["encoder_epoch"], mix_epoch=best["epoch"]
    )
    scores = compare(*models, folder=export_dir, license_info=LICENSE)
    scores["pytorch"] = metrics
    scores["label_source"] = "MTG mood/theme tags and within-split transition proxies"
    scores["benchmark"] = "ORT CPU, two threads, batch 1, 5 warmups, 30 measured runs"
    scores["hardware"] = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "unknown",
    )
    scores["windows"] = SPEC["window_seconds"]
    # Candidate for local size/quality review only.
    for name in (ENC, MIX):
        if scores["performance"][name]["fp32"]["max_abs_diff"] >= 1e-4:
            raise ValueError(f"{name} parity")
    (export_dir / "comparison.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False)
    )
    shutil.copyfile(export_dir / "comparison.json", DRIVE / "comparison.json")
    shutil.copyfile(export_dir / "int8/manifest.json", DRIVE / "manifest.json")
    for p in sorted(DRIVE.iterdir()):
        print(p.name, p.stat().st_size)
    print("Finished", flush=True)


if __name__ == "__main__":
    experiment()
