# Seto-Audio Specification

## 1. `seto_audio_encoder.onnx`

- **Input**: mono 16 kHz log-Mel spectrogram computed from a 10–15 s window (exact `sample_rate`, `n_fft`, `hop_length`, `n_mels`, `f_min`, `f_max`, normalization mean/std recorded in `model_spec.json`).
- **Backbone**: compact quantization-friendly encoder (e.g., MobileNetV4 / EfficientNet-lite / ConvNeXt-tiny audio variant).
- **Size target**: 4–8 MB INT8 (≤ 16 MB FP16).
- **Dynamic axis**: batch dimension `B`.
- **Outputs**:
  - `embedding`: `float32[B, D]` (`D` = 256 or 512), L2-normalized.
  - `mood`: `float32[B, 10]`, calibrated scores in `[0, 1]` matching Kasane's `NeuralFeatures` order:
    1. `valence`
    2. `arousal`
    3. `happy`
    4. `sad`
    5. `relaxed`
    6. `aggressive`
    7. `danceable`
    8. `energetic`
    9. `atmospheric`
    10. `focused`

## 2. `seto_mix_scorer.onnx`

- **Purpose**: scores a candidate transition from track A's outro to track B's intro using frozen encoder embeddings plus scalar DSP features.
- **Size target**: 50–300 KB.
- **Inputs** (dynamic batch axis `B`):
  - `emb_outro_a`: `float32[B, D]`
  - `emb_intro_b`: `float32[B, D]`
  - `transition_features`: `float32[B, 5]` = `[delta_bpm_ratio, key_compatibility, delta_energy, vocal_overlap_risk_a, vocal_overlap_risk_b]`
- **Outputs**:
  - `transition_score`: `float32[B, 1]` in `[0, 1]`
  - `recommended_crossfade_sec`: `float32[B, 1]` bounded to `[2.0, 12.0]`
  - `mix_style_logits`: `float32[B, 4]` for `["cut", "short_blend", "long_blend", "bass_swap"]`

## 3. Kasane `manifest.json` (`NeuralModelPack`)

```json
{
  "id": "seto-audio",
  "title": "Seto-Audio (Mood + Smart Mix)",
  "version": "seto-audio-1",
  "license": "<SPDX-or-clear-license>",
  "licenseUrl": "https://...",
  "licenseNote": "Attribution and license scope separate from Kasane's GPL-3.0 code.",
  "files": [
    {
      "name": "seto_audio_encoder.onnx",
      "sizeBytes": 0,
      "sha256": "<64-char-lowercase-hex>"
    },
    {
      "name": "seto_mix_scorer.onnx",
      "sizeBytes": 0,
      "sha256": "<64-char-lowercase-hex>"
    },
    {
      "name": "model_spec.json",
      "sizeBytes": 0,
      "sha256": "<64-char-lowercase-hex>"
    }
  ]
}
```

## 4. Verification Gates

1. `pytest` CPU smoke tests pass (feature extraction, forward shapes, export parity, quantization, manifest checksums).
2. PyTorch vs ONNX FP32 parity: `max_abs_diff < 1e-4`.
3. Offline evaluation report produced for Mood (ROC-AUC, PR-AUC, ECE, CPU ms/window) and Smart Mix (NDCG@5, MRR, `outro_A -> intro_B` vs full-track check).
4. Colab notebook (`notebooks/train_seto_audio.ipynb`) supports Google Drive checkpoint resume.
