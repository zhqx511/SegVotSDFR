# PROTOCOL: new_mbz3 official-list 882 with-TTA four-model + four-vote

Date: 2026-12-01 (Asia/Shanghai)
Ticket: t227u
Run dir (ADD-only): /data/zhengquanxin/work/backup/lunwen/src_fuxian/t227u_new_mbz3_tta882_20261201

## What this is
Four-model with-TTA inference of the new_mbz3 pack on the locked official 882 list,
then per-case Dice / HD95 / ASSD for the four arms (SAX2D, SAX3D, LAX2D, LAX3D)
and the four nested votes (ge1=VoteUnion, ge2=Vote2+, ge3=Vote3+, ge4=Vote4).

This does not replace the paper's locked official pack, which remains new_mbz2
at /data/t411_882/new_mbz2/ (results.csv md5 e40e49295dbafc9530750123a79f04c5).
This run never writes under /data/t411_882/.

## Source of new_mbz3
- Pack: /data/t391_cascade/packs/new_mbz3/pack.json (updated 2026-11-19T20:17:27+08:00)
- Scheme: sax2d_GT_dilate4_pad16__other_arms_unchanged_from_new_mbz2
- SAX2D: retrained donor-GT dilate4+pad16 checkpoints under
  /data/t391_cascade/new_mbz3/nnUNet_results/Dataset460-469_*/.../checkpoint_final.pth
- SAX3D / LAX2D / LAX3D: unchanged new_mbz2 (same files as new_mbz1) under
  /data/t391_cascade/nnUNet_results/
- Verified 2026-12-01: 40/40 checkpoint_final.pth present and non-empty.

## Inference protocol
Identical to official new_mbz2 with-TTA (t411_case_worker), not the new_mbz1 pred-ROI
cascade, and not the later iterative-SAX2D-ROI experiments (sax2d_iter_882, reg_roi_mbz3).
- One TotalSeg dilate4+pad16 window shared by all four arms
- TTA + volume-gate merge (tta_lib), same as t411
- No GT-ROI fallback if TotalSeg is missing/empty
- Case list: /root/work/backup/lunwen/per_case_nonbladder_882.csv
  (md5 16da48dde1c18a89f19c214ddda94ce2)
- Jobs: 831 abdomen + 17 MM-WHS volumes = 848 jobs / 882 case scores
- Target GT is used for evaluation only

## Metrics
- Dice: same formula as t411_case_worker (2*inter/(|p|+|g|), NaN if GT empty)
- HD95 / ASSD: medpy binary.hd95 / binary.assd, connectivity=1,
  spacing = GT NIfTI zyx mm
- Empty pred or empty GT: HD95/ASSD recorded as null (not 0)

## Compute
- GPU0-3 only, 3 processes per card (12 slots). Proven t411 peak ~22 GiB;
  4/card would exceed 80 GiB.
- Do not touch GPU4-7 (t219u official-pack 3/4-fold training) or the t213u
  64-worker pack HD job.
- HD/ASSD scoring uses a small CPU pool (8 workers) so it does not starve
  the 64-worker 3.1 job.

## Honest ETA note
t411 new_mbz2 mean job wall was 679.3 s over 848 jobs. At 12 exclusive slots:
848 * 679.3 / 12 / 3600 ~ 13.3 h. Launched around 19:50 Asia/Shanghai 2026-12-01,
that lands around 09:10 on 2026-12-02, after the 08:00 target. TTA and the 882
set were not dropped. HD/ASSD is overlapped on CPU as cases finish.
