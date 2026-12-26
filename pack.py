"""Export, check and time CPU candidates. Smoke artifacts are temporary."""

import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from onnxruntime.transformers.float16 import convert_float_to_float16

from seto import SPEC, Encoder, Features, MixScorer

ENC = "seto_audio_encoder.onnx"
MIX = "seto_mix_scorer.onnx"
NAMES = {
    ENC: (["log_mel"], ["embedding", "mood"]),
    MIX: (
        ["emb_outro_a", "emb_intro_b", "transition_features"],
        ["transition_score", "recommended_crossfade_sec", "mix_style_logits"],
    ),
}


def manifest(folder, license_info, version):
    files = []
    for name in (ENC, MIX, "model_spec.json"):
        data = (folder / name).read_bytes()
        files.append(
            dict(
                name=name, sizeBytes=len(data), sha256=hashlib.sha256(data).hexdigest()
            )
        )
    result = dict(
        id="seto-audio",
        title="Seto-Audio (Mood + Smart Mix)",
        version=version,
        files=files,
        **{k: license_info[k] for k in ("license", "licenseUrl", "licenseNote")},
    )
    (folder / "manifest.json").write_text(json.dumps(result, indent=2))


class Reader(CalibrationDataReader):
    def __init__(self, names, samples):
        self.items = iter(dict(zip(names, batch)) for batch in samples)

    def get_next(self):
        return next(self.items, None)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def export(folder, name, model, inputs, calibration):
    model = model.cpu().eval()
    names, outputs = NAMES[name]
    paths = {kind: folder / kind / name for kind in ("fp32", "fp16", "int8")}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        (path.parent / "model_spec.json").write_text(json.dumps(SPEC, indent=2))
    torch.onnx.export(
        model,
        inputs,
        str(paths["fp32"]),
        input_names=names,
        output_names=outputs,
        opset_version=17,
        dynamo=False,
        dynamic_axes={key: {0: "B"} for key in names + outputs},
    )
    onnx.save(
        convert_float_to_float16(onnx.load(paths["fp32"]), keep_io_types=True),
        paths["fp16"],
    )
    quantize_static(
        str(paths["fp32"]),
        str(paths["int8"]),
        Reader(names, calibration),
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
    )
    measurements = {}
    for kind, path in paths.items():
        runner = session(path)
        error = 0.0
        for batch in (len(inputs[0]), 1):
            args = tuple(x[:batch] for x in inputs)
            feed = dict(zip(names, [x.numpy() for x in args]))
            for ref, out in zip(model(*args), runner.run(None, feed), strict=True):
                assert ref.shape == out.shape and np.isfinite(out).all()
                error = max(error, float(np.max(np.abs(ref.numpy() - out))))
        if kind == "fp32" and error >= 1e-4:
            raise ValueError(f"{name} parity {error}")
        for _ in range(5):
            runner.run(None, feed)
        times = []
        for _ in range(30):
            start = time.perf_counter()
            runner.run(None, feed)
            times.append(1000 * (time.perf_counter() - start))
        measurements[kind] = dict(
            sizeBytes=path.stat().st_size,
            max_abs_diff=error,
            median_ms=float(np.median(times)),
            p95_ms=float(np.percentile(times, 95)),
        )
        print(
            name,
            kind,
            path.stat().st_size,
            "max_abs",
            error,
            "median_ms",
            np.median(times),
        )

    return measurements


def smoke(folder):
    torch.manual_seed(7)
    torch.set_num_threads(2)
    n = SPEC["sample_rate"] * SPEC["window_seconds"]
    x = Features()(torch.randn(6, n))
    d = SPEC["embedding_dim"]
    for name, model, tensors in [
        (ENC, Encoder(), (x,)),
        (MIX, MixScorer(), (torch.randn(6, d), torch.randn(6, d), torch.rand(6, 5))),
    ]:
        export(
            folder,
            name,
            model,
            tuple(t[:2] for t in tensors),
            [tuple(t[2:].numpy() for t in tensors)],
        )
    for kind in ("fp32", "int8", "fp16"):
        dest = folder / kind
        manifest(
            dest,
            dict(
                license="NOASSERTION",
                licenseUrl="https://spdx.org/",
                licenseNote="Disposable synthetic smoke test",
            ),
            "smoke",
        )
        for item in json.loads((dest / "manifest.json").read_text())["files"]:
            path = dest / item["name"]
            assert item["sizeBytes"] == path.stat().st_size
            assert (
                hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
                == item["sha256"]
            )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp))


def evaluate_cached(enc, scorer, tracks, groups):
    """Reuse each ONNX boundary prediction on the exact same candidate IDs."""
    from torch.utils.data import DataLoader, TensorDataset
    from train import evaluate, mood_metrics

    vectors, probs, labels = [], [], []
    for x, y in DataLoader(tracks, 4):
        z, p = enc(x.flatten(0, 1))
        vectors.append(z.reshape(len(y), 3, -1))
        probs.append(p.reshape(len(y), 3, -1).mean(1))
        labels.append(y)
    z = torch.cat(vectors)
    left, right = zip(*groups.references)
    pairs = TensorDataset(
        z[list(left), 2, None, :].expand(-1, 6, -1),
        z[torch.tensor(right), 0],
        groups.tensors[2],
    )
    report = evaluate(scorer, pairs, "mix", "cpu")
    # Full-track similarities are measured once in PyTorch, not recomputed here.
    report.pop("full")
    return mood_metrics(torch.cat(labels).numpy(), torch.cat(probs).numpy()), report


def compare(encoder, mix, data, groups, folder, license_info=None):
    """Use training inputs for calibration and fixed validation/test groups for evaluation."""
    from torch.utils.data import DataLoader

    from train import evaluate, pairs

    def inputs(name, batch):
        if name == ENC:
            return (batch[0].flatten(0, 1),)
        a, b, labels = batch
        return (
            a.flatten(0, 1),
            b.flatten(0, 1),
            labels[:, :, :5].flatten(0, 1).contiguous(),
        )

    performance = {}
    for name, model, ds in [(ENC, encoder, data), (MIX, mix, groups)]:
        sample = inputs(name, next(iter(DataLoader(ds["validation"], 2))))
        batches = DataLoader(ds["train"], 4)
        from itertools import islice

        calibration = (
            tuple(t.numpy() for t in inputs(name, b)) for b in islice(batches, 16)
        )
        performance[name] = export(folder, name, model, sample, calibration)

    def wrap(path):
        runner = session(path)
        keys = [v.name for v in runner.get_inputs()]

        def predict(*args):
            feed = dict(zip(keys, [v.numpy() for v in args]))
            return tuple(torch.from_numpy(x) for x in runner.run(None, feed))

        return predict

    scores = {"performance": performance}
    for kind in ("fp32", "fp16", "int8"):
        root = folder / kind
        enc, scorer = wrap(root / ENC), wrap(root / MIX)
        scores[kind] = {}
        for split in ("validation", "test"):
            print("CPU evaluation", kind, split, flush=True)
            if hasattr(groups[split], "references"):
                mood, ranking = evaluate_cached(enc, scorer, data[split], groups[split])
            else:
                mood = evaluate(enc, data[split], "encoder", "cpu")
                ranking = evaluate(scorer, pairs(data[split], enc), "mix", "cpu")
            scores[kind][split] = dict(mood=mood, mix=ranking)
            if kind != "fp32":
                ref = scores["fp32"][split]
                scores[kind][split]["drop"] = {
                    "macro_ap": ref["mood"]["macro_ap"] - mood["macro_ap"],
                    **{
                        k: ref["mix"]["model"][k] - ranking["model"][k]
                        for k in ("ndcg5", "mrr")
                    },
                }
        if license_info:
            manifest(root, license_info, f"seto-audio-1-{kind}")
    (folder / "comparison.json").write_text(json.dumps(scores, indent=2))
    return scores
