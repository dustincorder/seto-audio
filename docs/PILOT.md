# MTG pilot, 2026-12-26

Colab T4, pretrain.py at 9fa9de1, official MTG repository
`cafd8e20c265ed84f1e61f1c875327971f43a62f`, split 0 train.
Archive `autotagging_moodtheme_melspecs-00.tar` matched upstream SHA-256
`81a21678b3b40a3bc1e3a83ff3682637878baada72e92e6e3f260a195870a67f`.

112 center crops, 52 of 56 tags present. Two separate invocations with
--epochs 1 then --epochs 2 resumed from step 7 and finished at step 14.
Last minibatch BCE was 0.493419 and 0.263521 respectively.
These are training diagnostics only. No validation, calibration, transition
training, export or device benchmarks were performed. One CPU forward
contract test passed in Colab.

Checkpoint SHA-256
`062f5eaa2e0dda01afb07f7fbfa4cfb4cb28c1b1e76d9ba33152a3fac6043230`.
Use the same archive for resume. The notebook targets a separate Drive
path. Copy the pilot there as mtg.pt before resuming with epochs above 2.
