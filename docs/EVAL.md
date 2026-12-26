# Seto-Audio evaluation, 2026-12-26

## Run status

Metadata audit and CPU smoke tests only. Zero audio tracks processed in
this run, zero trained 16 kHz checkpoints and zero real transition groups.
The historical 12 kHz pilot is excluded. No validation/test model estimates,
calibration results, quantization quality estimates or release manifest exist.
The MTG license index did not identify public-domain recordings eligible
for direct retrieval. Public-domain titles alone do not establish recording
rights. See [dataset terms](https://github.com/MTG/mtg-jamendo-dataset#license).
No FMA or personal library data was used.

## Metadata audit and label definitions

[MTG-Jamendo split 0](https://github.com/MTG/mtg-jamendo-dataset/tree/cafd8e20c265ed84f1e61f1c875327971f43a62f/data/splits/split-0),
CC BY-NC-SA 4.0 metadata. No duplicate track IDs or PATH values in the
17,982 checked rows. Counts below describe source tags only.

| Head | Positive if any source tag is present | Train | Validation | Test |
|---|---|---:|---:|---:|
| All tracks | |9949|3802|4231|
| valence | positive happy uplifting hopeful fun |1555|645|535|
| arousal | fast powerful energetic action sport |1364|356|425|
| happy | happy |927|392|338|
| sad | sad melancholic |558|236|309|
| relaxed | relaxing calm soft |1157|453|418|
| aggressive | heavy powerful action |493|125|152|
| danceable | groovy party upbeat |408|286|184|
| energetic | energetic |857|233|267|
| atmospheric | soundscape space dream nature |1375|388|374|
| focused | meditative background |778|183|267|

These binary weak labels treat missing tags as zero. They can miss positives.
Valence and arousal denote high values only. Focus and aggression in particular
are hypotheses needing human validation. Track tags supervise all three
10 s windows. Evaluation averages probabilities per track and reports ROC-AUC,
average precision (stepwise PR-AUC) and 10-bin ECE. Undefined areas are null.
Encoder selection maximizes validation macro AP. Sigmoid outputs have no
post-hoc calibration yet.

## Proposed Smart Mix v1 protocol

Within each split, use frozen embeddings. Each query pairs its outro with
one compatible intro and five hard negatives sharing at least one genre.
Require a shared positive mood, tempo difference at most 8% relative to A,
RMS gap at most 5 dB and compatible keys (relative major roots equal or
a fifth apart). Estimate keys by correlation with major/minor profiles.
Negatives require at least 20% tempo difference or 10 dB gap. Choose the
five smallest tempo ratio difference plus dB gap divided by 20 among those.
Exclude self-pairs and queries lacking candidates. The two vocal risk
features are crude 300–3400 Hz power fractions, sensitive to instruments.

Use cut/2 s for negatives. For positives with both RMS coefficients of
variation below 0.45, use bass_swap/7 s if tempo differs by under 2.5%
and energy by under 2 dB, otherwise long_blend/9 s. Other positives
use short_blend/4 s. These are proxy rules without DJ annotations.
Rank by transition score, report NDCG@5 and MRR with pessimistic ties
and compare cosine rankings for boundary embeddings and normalized
mean embeddings over windows spanning the track. Select by validation
NDCG@5. The scorer sees features used to define its targets, so high
proxy scores could reflect rule replication alone.

## CPU smoke results

Colab Intel Xeon 2.20 GHz, ONNX Runtime 1.32.0 CPU, two intra-op threads,
batch one, five warmups, median of 30 runs. Excludes audio preprocessing.
Seed 7, untrained models, synthetic noise and vectors. Opset 17, dynamic
batches 1 and 2. Maximum absolute error covers all outputs relative to
PyTorch FP32, including crossfade seconds and style logits for the scorer.

| Model | Precision | Bytes | Max abs error | Median ms |
|---|---|---:|---:|---:|
| Encoder | FP32 |19383828|5.96e-8|21.186|
| Encoder | FP16 |9696926|3.54e-5|29.183|
| Encoder | INT8 |4897540|0.002348|21.615|
| Scorer | FP32 |203837|1.49e-7|0.0368|
| Scorer | FP16 |104748|0.000403|0.0487|
| Scorer | INT8 |58556|0.09041|0.0488|

FP32 passed the strict 1e-4 gate. INT8 uses static per-channel weight
quantization of Conv/Gemm/MatMul. Synthetic calibration is only for
testing. The production comparison uses train batches for calibration
and recomputes frozen embeddings per precision. Smoke manifests were
checked against actual byte counts and SHA-256, then discarded. Supply
approved licensing fields to pack.compare before creating candidate
manifests. No artifacts were promoted.

## Storage and compute

Drive was not mounted. This run wrote 0 files (0 bytes) there. Existing
Drive usage is unknown. All dataset metadata stayed in /content/data.
The notebook restricts persistent writes to MyDrive/seto-audio/last.pt,
best.pt and lightweight JSON reports in that directory. The active stage
overwrites last after every epoch and best on validation improvement.

CPU only. Six tests passed in 33.33 s (eight warnings). After shutdown,
Colab reported 152.59 CU remaining, 0.00 CU/h and zero active assignments.
