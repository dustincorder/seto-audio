# Seto-Audio

Compact, offline, on-device audio intelligence models for **Kasane** (Android + Linux desktop), part of the **Seto** model family.

## Architecture

One shared audio encoder plus one lightweight transition scorer:

1. **`seto_audio_encoder.onnx`** (target: 4–8 MB INT8 / ≤ 16 MB FP16)
   - Runs once per track window (`intro`, `core`, `outro`) on mono 16 kHz audio.
   - Outputs an L2-normalized timbre/energy/groove `embedding` and 10 calibrated `mood` scores matching Kasane's `NeuralFeatures`.
2. **`seto_mix_scorer.onnx`** (target: 50–300 KB)
   - Small MLP/gating scorer trained on frozen encoder embeddings so it can be retrained in minutes without touching the backbone.
   - Scores how smoothly track A's outro blends into track B's intro and recommends crossfade duration + mix style.

Training runs on **Google Colab with GPU compute units (CU)** with resumable Google Drive checkpoints. Inference runs strictly offline on CPU via ONNX Runtime.

## Key Documents

- [`AGENTS.md`](AGENTS.md) — rules for automated coding agents (Codex, Claude Code, Gemini, Cursor).
- [`docs/SPEC.md`](docs/SPEC.md) — tensor contracts, `model_spec.json`, `manifest.json` (Kasane `NeuralModelPack`), evaluation metrics, and Colab workflow.

## Historical 12 kHz research pilot

Use [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset#license)
(Bogdanov et al., 2019), official mood/theme precomputed Mel archives and
split 0 train tags. Metadata is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Recordings have individual CC terms in upstream `audio_licenses.txt`.
Jamendo restricts this dataset to non-commercial research and academic use.
Obtain written permission before commercial use or product integration.
Keep derived checkpoints private pending license review.

See [PILOT.md](docs/PILOT.md) for the historical experiment. Its 56-tag
classifier and frontend are incompatible with the new ten-output workflow.

## Kasane training

Upload the Python modules and model_spec.json to /content
and use [the Colab notebook](notebooks/train_seto_audio.ipynb).
Use PyTorch and matching torchaudio, librosa, NumPy, scikit-learn,
ONNX and ONNX Runtime. Run `python -m pytest -q` for CPU smoke tests.

The notebook reads authorized mono or multichannel recordings from
`/content/data/audio/<PATH from MTG TSV>` or existing matching NPZ caches
from `/content/data/features`. It fetches metadata, annotations and descriptors. Use an ephemeral
runtime. No dataset, ONNX binary or feature cache goes to Drive.
Resume with the same split, model specification and inputs. Once mix training
starts, both checkpoint files contain the frozen best encoder alongside
the scorer. The previous pilot notebook has been replaced.

See [EVAL.md](docs/EVAL.md) for the data mapping, limitations and measurements.

For the multi-source run, stage authorized DEAM and DJ Mix inputs at
`/content/data/{deam,djmix}/audio/<id>.<extension>`, using DEAM song IDs and
DJ track IDs respectively. Equivalent NPZ files go in each source's
`features/` directory. All three sources are required for run(). Missing
DJ labels do not trigger automatic proxy training.

To reproduce the separate CPU references, run the notebook setup cell
then `python annotations.py` and `python benchmarks.py` in /content.
These commands use pandas, pyarrow, huggingface_hub and requests in
addition to the training dependencies. See the licensing notes in EVAL.md.

The first notebook cell validates feature coverage before Drive is mounted.
With only the downloaded tables, choose `MODE = "references"` on a CPU
runtime. This runs the DEAM, DJ and MTG reference benchmarks and skips
Drive, checkpointing and model export. For `MODE = "train"`, a zero
count means the cache is absent or its filenames do not match the split.
The DEAM file `features.csv` contains openSMILE descriptors, not log-Mel
windows. Re-run setup after adding inputs. Restart the kernel after changing
an imported Python module.

## MTG-only research run

The notebook now defaults to `MODE = "mtg"`. This standalone option
needs only MTG split-0 metadata, staged recordings and the Python modules
including mtg_run.py. The three-source requirement above applies to
`MODE = "train"`. Under `/content/data/audio`, use the exact paths from
the TSV files. For example, `04/1219404.low.mp3` is used if
`04/1219404.mp3` is absent. Existing complete NPZ caches may be reused.
Run on a fresh VM when changing datasets or frontends. Do not mix
checkpoints from different experiments in the same Drive folder.

The command-line equivalent after staging metadata and inputs on Colab
and mounting Drive is

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'from corpus import extract; extract(resume=True)'
python -u mtg_run.py
```

This uses 12 encoder epochs then 20 scorer epochs. It trains all ten
heads on weak tags and uses proxy transition groups. No DEAM ratings
or observed DJ transitions enter this mode. Best and last checkpoints,
comparison.json and the INT8 candidate manifest are in MyDrive/seto-audio.
Copy /content/data/exports off the VM before shutdown to retain the
FP32, FP16 and INT8 candidates. This is a private research workflow.

## Licensing & Rights Holders

The research model weights published in the Releases of this repository were trained on the [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset#license) dataset (metadata under CC BY-NC-SA 4.0; individual recordings under their respective Creative Commons licenses) strictly for **non-commercial research and testing**.

If you are a rights holder, dataset maintainer, or representative with any questions, licensing concerns, or takedown requests, please open an issue at:

- **GitHub Issues:** https://github.com/dustincorder/seto-audio/issues
- **Private contact (without a public issue):** use the repository's **Security → Report a vulnerability** form (`https://github.com/dustincorder/seto-audio/security/advisories/new`).

Valid requests will be reviewed promptly, and the affected release artifacts will be removed if requested.
