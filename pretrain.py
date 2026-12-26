"""Research pretraining on official MTG-Jamendo Mel features, split 0."""
import argparse
import csv
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from seto import Encoder, SPEC


def load_data(root, archives):
    hashes = (root / "download/autotagging_moodtheme_melspecs_sha256_tars.txt").read_text()
    expected = {name: digest for digest, name in map(str.split, hashes.splitlines())}
    with (root / "splits/split-0/autotagging_moodtheme-train.tsv").open() as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows)
        tags = {Path(r[3]).stem: set(r[5:]) for r in rows}
    labels = sorted(set.union(*tags.values()))
    samples, targets, ids = [], [], []
    for path in sorted(archives):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected[path.name]:
                raise ValueError(f"Checksum mismatch: {path}")
        with tarfile.open(path) as tar:
            for entry in tar:
                key = Path(entry.name).name.split(".")[0]
                if not entry.name.endswith(".npy") or key not in tags:
                    continue
                x = np.load(io.BytesIO(tar.extractfile(entry).read()), allow_pickle=False)
                # Center ten seconds using the upstream Essentia time grid.
                width = round(SPEC["window_seconds"] * 12000 / 256)
                start = (x.shape[1] - width) // 2
                if start < 0 or x.shape[0] != SPEC["n_mels"]:
                    raise ValueError(entry.name)
                samples.append(torch.tensor(x[:, start:start+width], dtype=torch.float32))
                targets.append([label in tags[key] for label in labels])
                ids.append(key)
    x = torch.stack(samples).unsqueeze(1)
    x = (x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True).clamp_min(1e-6)
    return x, torch.tensor(targets, dtype=torch.float32), labels, ids


def train(root, archives, checkpoint, epochs):
    torch.manual_seed(42)
    x, y, labels, ids = load_data(root, archives)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device, x.shape, len(labels), "tags", int(y.any(0).sum()), "represented", flush=True)
    model = nn.Sequential(Encoder().backbone, nn.Linear(SPEC["embedding_dim"], len(labels))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 5, gamma=0.5)
    epoch = step = offset = 0
    order = None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state["ids"], state["labels"], state["spec"]) != (ids, labels, SPEC):
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"])
        epoch, step, offset, order = (state[k] for k in ("epoch", "step", "offset", "order"))
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    while epoch < epochs:
        if order is None:
            order = torch.randperm(len(ids))
        idx = order[offset:offset+16]
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[idx].to(device)), y[idx].to(device))
        if not loss.isfinite():
            raise ValueError("Nonfinite loss")
        loss.backward()
        optimizer.step()
        step += 1
        offset += len(idx)
        if offset == len(ids):
            scheduler.step()
            epoch += 1
            offset, order = 0, None
        if not offset or step % 100 == 0:
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                            epoch=epoch, step=step, offset=offset, order=order, ids=ids,
                            labels=labels, spec=SPEC), tmp)
            tmp.replace(checkpoint)
            print("completed epochs", epoch, "step", step, "last batch BCE", loss.item(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--root", type=Path, default=Path("mtg/data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mtg.pt"))
    parser.add_argument("--epochs", type=int, default=1)
    train(**vars(parser.parse_args()))
