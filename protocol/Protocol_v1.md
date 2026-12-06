# Bài 9 – Protocol v1 (frozen before any training): transfer learning for lung nodule malignancy with few target patients
Target journal: Biomedical Engineering Letters (Springer). Authors: Quang-Tuyen Lai, Thanh-Nghia Nguyen (corresponding).

## Question
When a site has few outcome-labeled patients, how much does starting from a model pretrained on another public dataset
(LIDC-IDRI radiologist ratings) help, compared with training from scratch, and which transfer strategy is best?
Endpoint: discrimination (AUC) on held-out NLST and external DLCS as a function of the number of target patients.

## Data
- Source: LIDC-IDRI 3-class rating model (residual 3D CNN, NoduleClassifier3D, 32-mm 1-mm patches, trained on the
  non-held LIDC patients; existing checkpoints resclf_3cls_c32_s{0,1,2}; never saw LUNA25/NLST/DLCS).
- Target training pool: LUNA25 public development set (6163 nodules, 2120 patients, outcome labels).
- Test 1 (held-out NLST): independent NLST nodules from the paper-1 set with no patient overlap with LUNA25 (2617 nodules,
  648 patients, 745 malignant). Nodule-level AUC with patient-cluster bootstrap (2000).
- Test 2 (external): DLCS, 1613 patients, patient-level AUC (score = max over nodules), patient bootstrap.
- No DLCS or test data are used for training, model selection, or hyper-parameters.

## Arms (target = LUNA25)
1. Scratch: random init, all layers, AdamW lr 1e-3 (the paper-1 recipe).
2. Head retraining: LIDC weights, trunk frozen up to global pooling; fc_common + heads trained (lr 1e-3).
3. Last-block fine-tuning: LIDC weights, res2 + heads trained (lr 1e-4 trunk, 1e-3 heads).
4. Full fine-tuning: LIDC weights, all layers (lr 1e-4 trunk, 1e-3 heads).
5. Reference (no training on images): size-only logistic model (automatic diameter) fitted on the same target subset.
6. Secondary: FMCIB frozen features + logistic probe (C fixed at 3e-4, the median nested choice on LUNA25) on the same subsets.
All CNN arms: binary head Linear(3,2) on the 3-class logits; class-weighted cross-entropy; batch 32; weight decay 1e-3;
cosine schedule with 5 warm-up epochs; flips/rot90/±4-voxel jitter augmentation.

## Fractions, seeds, training length
- Target fractions of LUNA25 patients: 5, 10, 25, 50, 100% (patient-level random subsets; nested: each smaller subset
  is contained in the larger one for the same seed). Seeds 0, 1, 2 (subset draw and initialization; for transfer arms,
  seed s uses LIDC checkpoint s).
- No checkpoint selection (small subsets have too few cancers for a stable validation split): train for a fixed number of
  epochs E = round(60 / sqrt(fraction)) (5%: 268, 10%: 190, 25%: 120, 50%: 85, 100%: 60) and use the last epoch.

## Analysis
- Primary: AUC on held-out NLST per arm and fraction (mean of 3 seeds' scores; seed-level AUCs also reported).
- Primary comparison: full fine-tuning vs scratch at each fraction, paired patient-cluster bootstrap of the AUC difference
  (seed-averaged scores). Prespecified margin for "equivalent to scratch with all data": 0.02 AUC.
- "Patients saved": smallest fraction at which a transfer arm's AUC lower 95% bound is above (scratch 100% AUC − 0.02).
- Secondary: DLCS AUC; head vs last-block vs full; FMCIB probe; size-only baseline.
- Negative results are reported. Distinct from: CIBM/ICISN paper (zero-shot LIDC→LUNA25, no target training) and bài 8 R5
  (rule-out thresholds); no reuse of their analyses.

## Amendment A1 (06/12/2026, after smoke tests only, before any main run)
Smoke tests (5% subset, seed 0, 40 epochs; logs/smoke_runs.jsonl) showed that a randomly initialized binary head on the
LIDC 3-class logits could converge to an inverted solution (held-out NLST AUC 0.36 with full fine-tuning, while the
zero-shot LIDC model gives 0.87). For all transfer arms the binary head is therefore initialized at the zero-shot
decision (malignant logit minus the mean of the benign and indeterminate logits); scratch keeps a random head. The
zero-shot LIDC model (no target training) is added as a reference arm. No other change.
