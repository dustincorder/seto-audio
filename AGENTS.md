# AGENTS.md

Guidance for AI coding agents (Codex, Claude Code, Gemini, Cursor, and others) working on **Seto-Audio**.

`Seto-Audio` is the audio branch of the **Seto** model family, producing compact ONNX Runtime models executed completely offline on CPU inside **Kasane** (targeting a 2018 tablet and a 4-core laptop).

## 1. Architecture & Footprint Budgets

- **One shared backbone + one lightweight transition scorer**:
  - `seto_audio_encoder.onnx`: target **4–8 MB INT8** (≤ 16 MB FP16). Runs on 10–15 s mono 16 kHz windows (`intro`, `core`, `outro`).
  - `seto_mix_scorer.onnx`: target **50–300 KB**. Trains separately on frozen embeddings + scalar transition features.
- Keep inference **strictly CPU-friendly** and quantization-friendly (avoid exotic ops that break ONNX Runtime INT8/mobile execution).
- Never duplicate feature extraction specs: keep STFT/Mel parameters in a single source of truth (`model_spec.json`) used by both training and export.

## 2. Training Environment (Colab + CU)

- Design training scripts and `notebooks/train_seto_audio.ipynb` for **Google Colab with GPU compute units (CU)**.
- Support resumable checkpointing to Google Drive (model, optimizer, scheduler, RNG state, epoch/step) so interrupted sessions never lose CU.
- Keep CPU-only smoke tests fast so CI and local laptops can verify shapes, exports, and manifests without a GPU.

## 3. Data & License Hygiene

- Use open/research music datasets only (e.g., MTG-Jamendo Mood/Theme, FMA-small, MagnaTagATune, GTZAN) and document every dataset license clearly.
- Never commit copyrighted audio, raw datasets, API keys, tokens, or large binary weights/checkpoints into git.
- Do not fabricate training labels or present random pairings as intelligence. Document how pseudo-labels and hard negatives are constructed.

## 4. Export & Parity Contract

- Export both models to **ONNX opset 17+** with dynamic batch axis.
- Enforce numerical parity tests: PyTorch vs ONNX FP32 `max_abs_diff < 1e-4`.
- Benchmark INT8/FP16 quantization quality drop and CPU latency before promoting artifacts.
- Generate `manifest.json` matching Kasane's `NeuralModelPack` schema (`id`, `title`, `version`, `license`, `licenseUrl`, `licenseNote`, `files[]` with exact `name`, `sizeBytes`, and lowercase hex `sha256`).

## 5. Evaluation & Quality

- **Mood head**: report ROC-AUC / PR-AUC per head, calibration error (ECE), and CPU latency per window.
- **Smart Mix scorer**: report NDCG@5 and MRR on adjacent/curated smooth transitions vs random hard negatives, plus a sanity check comparing `outro_A -> intro_B` similarity against full-track similarity.
- Never weaken or delete tests or invent metrics. State clearly whether a result came from a smoke test or a full training run.

## 6. Commits & Hygiene

- Keep changes small and logical with imperative commit messages. Do not add AI attribution or tool trailers.
- Do not push, tag, publish weights, or delete remote checkpoints unless explicitly asked.
