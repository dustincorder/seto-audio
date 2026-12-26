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

## Research pretraining

Use [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset#license)
(Bogdanov et al., 2019), official mood/theme precomputed Mel archives and
split 0 train tags. Metadata is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Recordings have individual CC terms in upstream `audio_licenses.txt`.
Jamendo restricts this dataset to non-commercial research and academic use.
Obtain written permission before commercial use or product integration.
Keep derived checkpoints private pending license review.

Upload seto.py, model_spec.json and pretrain.py to /content and run
[the notebook](notebooks/train_seto_audio.ipynb) on a Colab GPU.
Python 3.11+, PyTorch, matching torchaudio and NumPy are required.
The pilot uses archive 00. Pass a fixed list of verified archives to
pretrain.py to expand the cohort. Center crops are held in host memory.
Resume with the same archive list and a larger total epoch count.

The temporary classifier uses all source tags, treating absent tags as
unobserved positives encoded as zero for multilabel BCE. Missing tags may be
false negatives. No synthetic mood mappings or transition pairs are used.
The [upstream frontend](https://github.com/MTG/mtg-jamendo-dataset/blob/master/scripts/melspectrograms.py)
uses 12 kHz Essentia features. Each crop is standardized independently.
Only the backbone is intended for transfer. Fine-tune and calibrate with
the 16 kHz frontend before evaluating Kasane's ten outputs. Normalization
in model_spec.json currently defaults to identity. No release artifacts.
