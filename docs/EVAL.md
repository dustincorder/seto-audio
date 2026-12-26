# Seto-Audio evaluation, 2026-12-26

## T4 training on staged MTG recordings

Run on 2026-12-26. These measurements cover the actual 16 kHz models.
Use the historical CPU and metadata sections below only for historical context.
This is an experimental, private research pack. The target labels are
weak supervision. No DEAM audio, human compatibility judgements or DJ
transitions were available in this run.

### Cohort and training

The user supplied 3,525 distinct low-bitrate recordings on temporary
Colab storage. All IDs were present in MTG mood/theme. Split 0 covered
3,397 IDs. Excluded 128 outside this split and one training recording
(track_1056400, 29.9976875 s decoded) shorter than three windows.
No additional tracks were assigned. The loader rejects repeated IDs
and paths across splits. This checks IDs, not acoustic duplicates.

| Split | Tracks | Transition queries |
|---|---:|---:|
| train | 1894 | 719 |
| validation | 690 | 170 |
| test | 812 | 178 |

The cohort and configuration signature is `e51798c6a8309d6b66049325c7291b3766e5cc8dd50010b9cf1b93e16bad0a8e`.
Notebook MTG metadata pin cafd8e20c265ed84f1e61f1c875327971f43a62f.
Source licensing and research restrictions below apply. A .low.mp3
file was used only when the corresponding .mp3 was absent.

Trained from scratch with seed 9 on a Colab T4. Each example uses
intro, midpoint and outro log-Mel windows from model_spec.json. The ten
heads use the tag unions in the metadata table below, including the
binary valence and arousal proxies. The loss is binary cross entropy on
each window. Track scores are means of the three sigmoid outputs.
No post-hoc calibration was fitted. Both stages use AdamW, initial LR
0.0003 halved every five epochs, batch size eight tracks or query groups.
Selected encoder epoch 7/12 by validation macro AP
and scorer epoch 20/20 by validation NDCG@5. The test split
did not participate in checkpoint selection.

### Mood, selected PyTorch encoder

AP is stepwise PR-AUC. ROC means ROC-AUC. ECE uses ten equal-width
probability bins. Positive counts describe weak labels.

| Head | Val + | Val ROC | Val AP | Val ECE | Test + | Test ROC | Test AP | Test ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| valence | 130 | 0.7005 | 0.3768 | 0.0257 | 101 | 0.7449 | 0.3253 | 0.0432 |
| arousal | 61 | 0.7854 | 0.2789 | 0.0464 | 67 | 0.7070 | 0.1651 | 0.0497 |
| happy | 74 | 0.7451 | 0.2827 | 0.0140 | 70 | 0.7823 | 0.2892 | 0.0298 |
| sad | 37 | 0.7069 | 0.0923 | 0.0065 | 64 | 0.6994 | 0.1590 | 0.0191 |
| relaxed | 61 | 0.5747 | 0.1059 | 0.0593 | 82 | 0.7159 | 0.1935 | 0.0475 |
| aggressive | 22 | 0.6579 | 0.1042 | 0.0108 | 27 | 0.8492 | 0.1692 | 0.0081 |
| danceable | 56 | 0.7307 | 0.1586 | 0.0439 | 38 | 0.7999 | 0.1554 | 0.0101 |
| energetic | 38 | 0.8076 | 0.1765 | 0.0452 | 44 | 0.6818 | 0.1030 | 0.0457 |
| atmospheric | 82 | 0.6901 | 0.2149 | 0.0211 | 112 | 0.6004 | 0.1831 | 0.0170 |
| focused | 23 | 0.6191 | 0.0502 | 0.0241 | 56 | 0.6120 | 0.0919 | 0.0114 |
| Macro | — | 0.7018 | 0.1841 | 0.0297 | — | 0.7193 | 0.1835 | 0.0282 |

### Smart Mix, frozen encoder and MTG proxies

This run explicitly used the MTG proxy protocol detailed below. Each
group has a shared-genre compatible positive and five within-split hard
negatives. We excluded boundaries at or below −60 dB or with nonfinite
DSP features. The score learns binary compatibility, style uses proxy
cross entropy, and only positives supervise duration with 0.1 times
smooth L1. The input scalars include rules used in the targets. Thus the
numbers measure proxy replication, not DJ quality. Some weakly labelled
negatives could make good real transitions.

Boundary ranks use cosine of outro A and intro B. Full-track ranks use
cosine of normalized mean embeddings across windows spanning each entire
track. Ties count against the positive.

| Score | Val NDCG@5 | Val MRR | Test NDCG@5 | Test MRR |
|---|---:|---:|---:|---:|
| model | 0.8860 | 0.8533 | 0.9097 | 0.8877 |
| boundary | 0.5208 | 0.4409 | 0.5556 | 0.4697 |
| full | 0.5353 | 0.4442 | 0.5797 | 0.4866 |

Duration MAE against positive proxy durations was
0.098 s on validation and
0.391 s on test. No manual style labels.

### Export and CPU measurements

ONNX opset 17, dynamic batch. Parity covers all outputs at batch 1
and the first validation batch (six encoder windows or twelve scorer
candidates). Only FP32 is subject to the strict 1e-4 maximum-error gate.
Quantized differences include all outputs, including seconds for the
scorer. Static INT8 calibration used the first 64 training tracks or
groups. CPU model-only latency on Intel(R) Xeon(R) CPU @ 2.00GHz, ORT 1.32.0, two
threads, batch one, five warmups then 30 timed calls, excluding DSP.

| Model | Precision | Bytes | Max abs vs PyTorch | Median ms | P95 ms |
|---|---|---:|---:|---:|---:|
| seto_audio_encoder.onnx | fp32 | 19387649 | 1.19209e-07 | 25.6571 | 35.4711 |
| seto_audio_encoder.onnx | fp16 | 9698608 | 0.000141695 | 32.3290 | 36.3974 |
| seto_audio_encoder.onnx | int8 | 4910535 | 0.0258789 | 24.1021 | 29.3869 |
| seto_mix_scorer.onnx | fp32 | 203837 | 7.15256e-07 | 0.0391 | 0.0510 |
| seto_mix_scorer.onnx | fp16 | 104748 | 0.000437379 | 0.0476 | 0.0805 |
| seto_mix_scorer.onnx | int8 | 58555 | 0.376663 | 0.0559 | 0.0768 |

All variants re-encode the same three windows per track, with candidate
IDs and DSP features fixed. Drops are FP32 minus candidate. Negative
values indicate an improvement on this sample.

| Split | Precision | Macro ROC | Macro AP | ECE | NDCG@5 | MRR | AP drop | NDCG drop | MRR drop |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | fp32 | 0.70180 | 0.18410 | 0.02969 | 0.88597 | 0.85333 | 0.00000 | 0.00000 | 0.00000 |
| validation | fp16 | 0.70179 | 0.18411 | 0.02969 | 0.88597 | 0.85333 | 0.00000 | 0.00000 | 0.00000 |
| validation | int8 | 0.70099 | 0.18506 | 0.03198 | 0.88108 | 0.84696 | -0.00095 | 0.00489 | 0.00637 |
| test | fp32 | 0.71927 | 0.18348 | 0.02816 | 0.90969 | 0.88773 | 0.00000 | 0.00000 | 0.00000 |
| test | fp16 | 0.71928 | 0.18344 | 0.02816 | 0.90969 | 0.88773 | 0.00004 | 0.00000 | 0.00000 |
| test | int8 | 0.71956 | 0.18559 | 0.02589 | 0.90030 | 0.87491 | -0.00211 | 0.00939 | 0.01283 |

### Storage

Each local precision directory under `artifacts/mtg-v1/` contains
the two ONNX files, model_spec.json and a Kasane manifest. The INT8
manifest was selected for the Drive report. None of these candidates
is approved for product integration. No recordings, ONNX binaries or
epoch archives were sent to Drive.

| MyDrive/seto-audio file | Bytes |
|---|---:|
| best.pt | 20037989 |
| comparison.json | 20756 |
| last.pt | 20037989 |
| manifest.json | 962 |
| Total | 40097696 |


The T4 run consumed 0.77 CU by reported balance difference (151.28
to 150.51 CU). After artifact verification and shutdown, Colab reported
zero active assignments and 0.00 CU/h. The CPU suite passed all 11 tests
before the short-recording preflight fix. The real run exercised that
fix and completed both training and export. The downloaded files passed
all manifest size and SHA-256 checks. Drive comparison.json and
manifest.json matched the local reports.

### Interpretation

INT8 reduced encoder latency by about 1.56 ms per window on this Xeon.
The FP32 scorer was faster and still fits the scorer size budget.
The all-INT8 candidate lost 0.00939 NDCG@5 and 0.01283 MRR on test.
Full-track cosine outperformed boundary cosine on both splits, so there
is no evidence here of a boundary-only similarity advantage. The learned
scorer has access to the DSP features used to construct labels.
Validation on independent DJ ratings and latency measurements on the
target devices remain open.

## Earlier 16 kHz smoke run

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

## Smart Mix proxy protocol for MTG and tests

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

## V1 multi-source research run (2026-12-26)

**These are independent reference measurements.** None of the three
systems uses the deployable encoder. Published tabular features cannot
recover the 16 kHz log-Mel windows needed for encoder supervision or DJ
boundary embeddings. No protected audio was fetched. No trained Kasane
ONNX model, quantization quality estimate or release manifest was produced.

### DEAM

[DEAM](https://cvml.unige.ch/databases/DEAM/) song-level annotations
from the [Kaggle mirror](https://www.kaggle.com/datasets/imsparsh/deam-mediaeval-dataset-emotional-analysis-in-music)
(listed CC BY-NC-SA 4.0) joined one-to-one on song_id with
[openSMILE descriptors](https://www.kaggle.com/datasets/gargibendale/opensmile-features-extracted-from-deam-dataset)
(mirror lists MIT, underlying data rights retained). All three CSV files
verified by SHA-256. No time-varying labels used. Map 1–9 ratings to
0–1 by subtracting one and dividing by eight. Split on SHA-256 of the
decimal ID, first eight hex digits modulo 100, thresholds 70 and 85.
This controls song IDs only. Artist and cross-dataset overlaps are unknown.

Ridge on 6,373 columns, standardized on 1,265 training rows and clipped
to ±8 SD. Validation selected alpha 10000 among 100, 1000 and 10000 by
mean MAE. Predictions clipped to [0,1]. Bias is prediction minus label,
a check of average calibration only.

| Split | n | Valence MAE | Arousal MAE | Valence bias | Arousal bias |
|---|---:|---:|---:|---:|---:|
| Validation |279|0.07898|0.08433|−0.00451|0.00048|
| Test |258|0.07708|0.08535|0.00091|0.01043|
| Test, train median |258|0.12223|0.13528|—|—|

### MTG descriptor reference

Official mtg-fast AcousticBrainz JSON archives 00–11, checked against
upstream hashes and removed after parsing. Same MTG research restrictions
and metadata license as above. Use 455 common numeric features from
lowlevel, rhythm and tonal, excluding metadata. ExtraTrees with 200 trees,
minimum leaf size 2, seed 42. Split 0 has 1,259 train, 496 validation,
536 test tracks with features. These ten targets use the weak label
table above, including the first two for this reference only. AP is
stepwise PR-AUC. ECE uses ten equal-width bins.

| Head | Val ROC | Val AP | Val ECE | Test ROC | Test AP | Test ECE |
|---|---:|---:|---:|---:|---:|---:|
| valence |.5409|.2270|.0500|.7462|.2857|.0406|
| arousal |.7858|.2316|.0298|.7565|.2051|.0292|
| happy |.5721|.1331|.0289|.8154|.2635|.0326|
| sad |.5439|.1061|.0019|.7410|.2767|.0286|
| relaxed |.6155|.1230|.0515|.7809|.3427|.0407|
| aggressive |.7468|.1147|.0099|.8507|.2655|.0182|
| danceable |.8051|.2095|.0247|.7726|.1599|.0063|
| energetic |.7253|.1290|.0351|.7234|.1342|.0212|
| atmospheric |.5742|.1331|.0253|.6736|.2741|.0117|
| focused |.4851|.0354|.0497|.7231|.1523|.0386|

Macro AP was 0.14425 on validation and 0.23598 on test. The gap and
small subset limit extrapolation to the full corpus.

### DJ Mix

[DJ Mix Dataset](https://github.com/mir-aidj/djmix-dataset) by Kim,
Yang and Nam. [Transition table](https://huggingface.co/datasets/djmix/transitions)
revision 8fb1fe1c91f7c8ac8cfc4dec4ca6ebc13a16efc5, eight Parquet shards,
64,748 distinct transition IDs. The dataset card specifies no license.
Keep research results internal pending rights review.

Overlap is previous mix cue-out minus next mix cue-in. These are estimated
alignment intervals, not observed fader movements or human compatibility
scores. Keep ordered, distinct-track intervals of 2–12 s with match rates
at least 0.6 on both sides. Hash mix IDs as above and exclude tracks found
in multiple partitions. This selects a short-transition subset.

| Split | Pairs | Median overlap, s | Tempo NDCG@5 | Tempo MRR |
|---|---:|---:|---:|---:|
| Train |1925|6.24|.7471|.6775|
| Validation |434|5.875|.7355|.6711|
| Test |332|6.09|.7618|.6967|

Rank one observed successor against five seeded random alternatives
excluding self and retained known successors. Unobserved transitions
are unlabeled, not verified failures. Score by absolute tempo proximity
using split-local medians of 60 × matched beats / matched track seconds.
These estimates use mix alignment information, so this is a retrospective
diagnostic. It does not measure neural ranking or unseen-track DSP.

### Integrated training path awaiting compatible inputs

The encoder applies eight MTG classification losses and direct DEAM
mean squared error on the first two outputs. DJ groups use observed
successors and five nearest-tempo alternatives from the split. Only
positives supervise duration. Unlabeled styles are masked, so style
logits remain untrained and must not be used. No evidence yet supports
promotion of this model. Real DJ inputs use track boundaries rather than
aligned cut points. Proxy groups remain available for tests only.

### V1 resource accounting

Colab CPU runtime, initial free space 226 GB. Temporary data included
115 MB DEAM, 1.3 GB DJ Mix and 250 MB MTG metadata. No GPU allocated.
Drive stayed unmounted, 0 bytes written. Eight tests passed in 45.96 s
with eight warnings. Runtime terminated, 0 active assignments, 0.00 CU/h.
Reported balance moved from 152.59 to 152.58 CU.
