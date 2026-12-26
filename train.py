"""Two-stage Kasane research training. Only local features enter the loaders."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from corpus import DATA, SPLITS, TAGS, metadata
from seto import SPEC, Encoder, MixScorer
from supervised import attach, dj_groups, encoder_loss

DRIVE = Path("/content/drive/MyDrive/seto-audio")


class Tracks:
    def __init__(self, tracks, split="unspecified"):
        self.cache = None
        self.items = [
            (key, DATA / "features" / f"{key}.npz", labels, genres)
            for key, (_, labels, genres) in tracks.items()
            if (DATA / "features" / f"{key}.npz").is_file()
        ]
        if not self.items:
            raise ValueError(
                f"No MTG features in {split}. Expected {DATA}/features/<track_id>.npz"
            )

    def __len__(self):
        return len(self.items)

    def preload(self):
        # Only the three deployment windows. Whole-track windows stay on disk.
        if self.cache is None:
            self.cache = [self[i] for i in range(len(self))]

    def __getitem__(self, i):
        if self.cache is not None:
            return self.cache[i]
        key, path, labels, genres = self.items[i]
        with np.load(path) as a:
            if str(a["spec"]) != str(SPEC):
                raise ValueError(key)
            x = a["x"]
            return torch.from_numpy(x[[0, int(a["core"]), -1]]), torch.Tensor(labels)


def mood_metrics(y, pred):
    direct = np.isnan(y[:, 2])
    extra = {}
    if direct.any():
        errors = pred[direct, :2] - y[direct, :2]
        extra = dict(
            deam_tracks=int(direct.sum()),
            deam_mae=np.abs(errors).mean(0).tolist(),
            deam_bias=errors.mean(0).tolist(),
        )
        y, pred = y[~direct, 2:], pred[~direct, 2:]
    report = {}
    for name, a, p in zip(list(TAGS)[-y.shape[1] :], y.T, pred.T):
        bins = np.minimum((p * 10).astype(int), 9)
        ece = sum(abs((a - p)[bins == i].sum()) for i in range(10)) / len(a)
        both = len(np.unique(a)) == 2
        report[name] = dict(
            roc=float(roc_auc_score(a, p)) if both else None,
            ap=float(average_precision_score(a, p)) if both else None,
            ece=float(ece),
            positives=int(a.sum()),
        )
    valid = [v["ap"] for v in report.values() if v["ap"] is not None]
    if not valid:
        raise ValueError("No evaluable heads")
    return dict(heads=report, macro_ap=float(np.mean(valid)), tracks=len(y), **extra)


@torch.no_grad()
def pairs(tracks, encode):
    if hasattr(tracks, "dj"):
        return dj_groups(tracks.dj, encode)
    vectors, dsp, full = [], [], []
    for _, path, _, _ in tracks.items:
        with np.load(path) as a:
            z = torch.cat(
                [encode(b)[0].cpu() for b in torch.from_numpy(a["x"]).split(16)]
            )
            vectors.append(z[[0, -1]])
            full.append(F.normalize(z.mean(0), dim=0))
            dsp.append(a["dsp"])
    dsp = np.array(dsp)
    vectors, full = torch.stack(vectors), torch.stack(full)
    groups = []
    references = []
    for i, (_, _, labels, genres) in enumerate(tracks.items):
        bpm, key, db, cv, vocal = dsp[i, 1]
        if db <= -60 or not np.isfinite(dsp[i, 1]).all():
            continue
        b, k, level, variability, mid = dsp[:, 0].T
        delta = np.abs(b - bpm) / max(bpm, 1)
        # Relative major pitch classes, then unison or a fifth apart.
        shift = ((k % 12 + 3 * (k >= 12)) - (key % 12 + 3 * (key >= 12))) % 12
        compatible = np.isin(shift, [0, 5, 7])
        gap = np.abs(db - level)
        pos, neg = [], []
        for j, (_, _, other, style) in enumerate(tracks.items):
            if (
                i == j
                or not genres.intersection(style)
                or level[j] <= -60
                or not np.isfinite(dsp[j, 0]).all()
            ):
                continue
            if (
                compatible[j]
                and delta[j] <= 0.08
                and gap[j] <= 5
                and np.dot(labels, other)
            ):
                pos.append(j)
            elif delta[j] >= 0.2 or gap[j] >= 10:
                neg.append(j)
        if not pos or len(neg) < 5:
            continue
        neg.sort(key=lambda j: delta[j] + gap[j] / 20)
        idx = [pos[i % len(pos)], *neg[:5]]
        references.append((i, idx))
        rows = []
        for j in idx:
            stable = max(cv, variability[j]) < 0.45
            style = (
                0
                if delta[j] >= 0.2 or gap[j] >= 10
                else 3
                if stable and delta[j] < 0.025 and gap[j] < 2
                else 2
                if stable
                else 1
            )
            rows.append(
                [
                    delta[j],
                    compatible[j],
                    gap[j],
                    vocal,
                    mid[j],
                    j == idx[0],
                    [2, 4, 9, 7][style],
                    style,
                    full[i] @ full[j],
                ]
            )
        groups.append(
            (vectors[i, 1].expand(6, -1), vectors[idx, 0], torch.Tensor(rows))
        )
    if not groups:
        raise ValueError("No eligible proxy groups. Expand the split.")
    result = TensorDataset(*(torch.stack(t) for t in zip(*groups)))
    result.references = references
    return result


def ranking(scores):
    # Positive is column zero. Count ties against the positive.
    rank = 1 + (scores[:, 1:] >= scores[:, :1]).sum(1).float()
    return dict(
        ndcg5=float(((rank <= 5) / torch.log2(rank + 1)).mean()),
        mrr=float((1 / rank).mean()),
    )


def batch_step(model, batch, stage, device, mtg_only=False):
    if stage == "encoder":
        x, y = batch
        p = model(x.flatten(0, 1).to(device))[1].reshape(len(y), 3, -1)
        if mtg_only:
            loss = F.binary_cross_entropy(p, y.to(device)[:, None].expand_as(p))
        else:
            loss = encoder_loss(p, y.to(device))
        return loss, (y, p.mean(1).detach().cpu())
    a, b, row = [x.flatten(0, 1).to(device) for x in batch]
    score, sec, style = model(a, b, row[:, :5])
    loss = F.binary_cross_entropy(score[:, 0], row[:, 5])
    positives = row[:, 5].bool()
    loss = loss + 0.1 * F.smooth_l1_loss(sec[positives, 0], row[positives, 6])
    labeled = row[:, 7] >= 0
    if labeled.any():
        loss = loss + F.cross_entropy(style[labeled], row[labeled, 7].long())
    return loss, tuple(
        t.detach().reshape(-1, 6).cpu()
        for t in (
            score,
            F.cosine_similarity(a, b),
            row[:, 8],
            (sec[:, 0] - row[:, 6]).abs(),
        )
    )


@torch.no_grad()
def evaluate(model, data, stage, device):
    outputs = [
        batch_step(model, batch, stage, device)[1] for batch in DataLoader(data, 8)
    ]
    values = [torch.cat(parts) for parts in zip(*outputs)]
    if stage == "encoder":
        return mood_metrics(*(t.numpy() for t in values))
    return dict(
        groups=len(data),
        duration_mae_sec=float(values[3][:, 0].mean()),
        **{name: ranking(t) for name, t in zip(("model", "boundary", "full"), values)},
    )


def fit(stage, model, data, epochs, folder, signature, device, mtg_only=False):
    last, best = folder / "last.pt", folder / "best.pt"
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 5, 0.5)
    start = step = 0
    high = -1.0
    frozen = {}
    encoder_epoch = None
    history = []
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError(
                "Different dataset or spec. Preserve existing checkpoints."
            )
        if state["stage"] != stage and stage == "encoder":
            model.load_state_dict(state["encoder"])
            return model.eval()
        if state["stage"] == stage:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["rng"])
            if device == "cuda" and state["cuda"] is not None:
                torch.cuda.set_rng_state(state["cuda"])
            start, step, high = state["epoch"], state["step"], state["high"]
            frozen = state.get("encoder", {})
            history = state.get("history", [])
            encoder_epoch = state.get("encoder_epoch")
        else:
            selected = torch.load(best, map_location="cpu", weights_only=True)
            frozen = selected["model"]
            encoder_epoch = selected["epoch"]
    for epoch in range(start, epochs):
        model.train()
        for batch in DataLoader(data["train"], 8, shuffle=True):
            opt.zero_grad()
            loss, _ = batch_step(model, batch, stage, device, mtg_only)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            opt.step()
            step += 1
        scheduler.step()
        report = evaluate(model.eval(), data["validation"], stage, device)
        metric = report["macro_ap"] if stage == "encoder" else report["model"]["ndcg5"]
        history.append(metric)
        print(
            stage,
            epoch + 1,
            "validation",
            metric,
            "best",
            max(high, metric),
            flush=True,
        )
        state = dict(
            stage=stage,
            history=history,
            encoder_epoch=encoder_epoch,
            mtg_only=mtg_only,
            spec=SPEC,
            signature=signature,
            model=model.state_dict(),
            encoder=frozen,
            optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
            epoch=epoch + 1,
            step=step,
            high=max(high, metric),
        )
        if metric > high:
            torch.save(state, best)
            high = metric
        torch.save(state, last)
        # Keep per-stage diagnostics off Drive, including for interrupted runs.
        log_dir = DATA if folder == DRIVE else folder
        (log_dir / f"{stage}.json").write_text(json.dumps(report, indent=2))

    model.load_state_dict(
        torch.load(best, map_location=device, weights_only=True)["model"]
    )
    return model.eval()


def prepare(mtg_only=False):
    """Validate all sources before touching Drive or creating a model."""
    tracks = metadata()
    cached = {p.stem for p in (DATA / "features").glob("*.npz") if p.is_file()}
    counts = {s: len(cached.intersection(rows)) for s, rows in tracks.items()}
    missing = []
    print("MTG matched tracks", counts)
    if not all(counts.values()):
        missing.append(f"MTG {DATA}/audio/<TSV PATH> or {DATA}/features/<track_id>.npz")
    for source, key in () if mtg_only else (("deam", "song_id"), ("djmix", "track_id")):
        folder = DATA / source
        n = sum(p.is_file() for p in (folder / "features").glob("*.npz"))
        print(source, "feature files", n)
        if not n:
            missing.append(
                f"{source} {folder}/audio/<{key}>.* or {folder}/features/<{key}>.npz"
            )
    if missing:
        raise ValueError(
            "Missing 16 kHz log-Mel inputs. CSV and Parquet annotations alone cannot train Seto. "
            "Stage recordings and run extract(), or provide matching caches.\n"
            + "\n".join(missing)
        )
    data = {s: Tracks(t, s) for s, t in tracks.items()}
    if mtg_only:
        return data
    attach(data)
    for name, ds in data.items():
        known = ds.dj.groupby("track_id_prev").track_id_next.agg(set)
        candidates = set(ds.dj.track_id_next)
        if not any(
            len(candidates - other - {key}) >= 5 for key, other in known.items()
        ):
            raise ValueError(
                f"{name} needs at least one DJ group with five alternative successors"
            )
    return data


def run(encoder_epochs=10, mix_epochs=5, mtg_only=False, folder=DRIVE):
    data = prepare(mtg_only)
    if not folder.parent.is_dir():
        raise RuntimeError("Mount Google Drive first")
    folder.mkdir(exist_ok=True)
    torch.manual_seed(9)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = {
        s: [[t[0] for t in ds.items], [] if mtg_only else ds.dj.tran_id.tolist()]
        for s, ds in data.items()
    }
    signature = hashlib.sha256(json.dumps([ids, SPEC, TAGS]).encode()).hexdigest()
    for ds in data.values():
        ds.preload()
    encoder = fit(
        "encoder", Encoder(), data, encoder_epochs, folder, signature, device, mtg_only
    )
    print("Encoding frozen windows", flush=True)
    groups = {s: pairs(ds, lambda x: encoder(x.to(device))) for s, ds in data.items()}
    print("Transition groups", {s: len(g) for s, g in groups.items()}, flush=True)
    mix = fit(
        "mix", MixScorer(), groups, mix_epochs, folder, signature, device, mtg_only
    )
    report = {
        s: dict(
            mood=evaluate(encoder, data[s], "encoder", device),
            mix=evaluate(mix, groups[s], "mix", device),
        )
        for s in SPLITS[1:]
    }
    report["training"] = dict(
        mtg_only=mtg_only,
        counts={s: len(ds) for s, ds in data.items()},
        groups={s: len(g) for s, g in groups.items()},
        signature=signature,
    )
    (DATA / "metrics.json").write_text(json.dumps(report, indent=2))
    return encoder, mix, data, groups
