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
