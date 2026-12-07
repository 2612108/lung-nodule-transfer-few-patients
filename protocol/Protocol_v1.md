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

## Amendment A2 (06/12/2026, after the blind mock review r1, BEFORE any of the runs below)
Reason: the v1 primary estimate averaged scores of three models trained on three *different* random subsets, so the
"106-patient" AUC was a 3-subset ensemble that no single site could build; and A1 was triggered by a held-out NLST AUC
in a smoke test. Changes (all decided before the new runs; results of v1 remain reported as a secondary analysis):
1. Primary estimand = single-run AUC: one model trained on one patient subset. Subsets k = 0..9 per fraction
   (k = 0..2 are the existing v1 runs; k = 3..9 new): subset order RandomState(1000 + k), torch seed k, transfer arms
   start from LIDC checkpoint k mod 3. At 100% all subsets are identical, so k varies only the initialization.
2. Summary per arm x fraction: mean single-run AUC over the 10 runs; 95% CI by a two-level bootstrap (resample runs,
   then held-out NLST patients; 2000 replicates). Paired difference vs scratch uses the same k.
3. Co-primary comparator: the zero-shot LIDC model (checkpoint k mod 3, no target training). A site without labels
   can use it directly, so "transfer is worthwhile" requires fine-tuning to beat both scratch and zero-shot.
4. Equivalence is claimed only with the v1 criterion (lower 95% bound > scratch-100% AUC - 0.02); CIs of differences
   that contain 0 are not called equivalence.
5. Sensitivity for A1 (no test data): transfer arms with a randomly initialized binary layer; after training the score
   sign is flipped if the AUC on the run's own LUNA25 training patients is below 0.5 (arms headR/lastR/fullR, 5% and
   10%, k = 0..9).
6. Sensitivity for annotation-source confounding: held-out NLST restricted to the LIDC-annot-NLST501 nodules (benign and
   malignant marked by the same readers).
7. DLCS and all comparisons other than (transfer vs scratch, transfer vs zero-shot) on held-out NLST are exploratory.

## Amendment A3 (06/12/2026, after blind mock review r3, BEFORE any DLCS training run)
Reason: review r3 showed that the size-only reference used an automatic diameter that correlates poorly (r = 0.47) with
the annotated diameter. With the annotated diameter, size alone gives AUC 0.978 on held-out NLST (benign LIDC-protocol
nodules ~5 mm vs project-annotated cancers ~32 mm) and 0.789 on DLCS (patient max diameter), equal to the best model.
Held-out NLST therefore cannot test malignancy features beyond size. A real site would also fine-tune on its own data.
Changes (decided before any DLCS training):
1. New primary experiment: within-DLCS learning curve. 5-fold patient-level cross-fitting, folds stratified by patient
   cancer status, 3 repeats (fold assignment RandomState(3000 + r)). For fold f of repeat r, the training pool is the
   other four folds; nested patient subsets of size 100, 200, 400, 800, and the whole pool (~1290) in the order
   RandomState(4000 + 10 r + f). Arms: scratch, last-block fine-tuning, full fine-tuning from the LIDC source models
   (checkpoint (5 r + f) mod 3; A1 initialization; same optimizer, augmentation, class weighting, fixed epochs
   E = round(60 * sqrt(2120 / n_patients)), last epoch). Training labels: DLCS nodule labels (Malignant_lbl).
2. Primary endpoint: patient-level AUC (maximum nodule score) on the held-out fold, pooled over the five folds of a
   repeat (cross-fitted AUC on all 1613 patients); reported as mean over the 3 repeats with patient-bootstrap 95% CI
   (2000 replicates, paired across arms). Nodule-level AUC is secondary.
3. Comparators on the same patients: (a) zero-shot LIDC model; (b) models trained on all LUNA25 patients with no DLCS
   training (scratch and full fine-tuning, k = 0..9, existing runs); (c) annotated size: maximum of (w, h) of the DLCS
   annotation, fit-free. Key questions: does local fine-tuning beat the zero-shot model, and does any model beat
   annotated size? Added value beyond size: logistic regression of [log size, model logit] fitted on the training
   pool only, evaluated on the held-out fold (cross-fitted), compared with size alone.
4. Held-out NLST results and all LUNA25-subset analyses become secondary; the size reference there is reported with the
   annotated diameter as well. No margin-based equivalence claims; differences whose CI contains 0 are "no evidence of
   a difference".

## Amendment A4 (07/12/2026, written before any FMCIB fine-tuning run; post hoc with respect to all DLCS results)

Reason: blind mock reviews r5–r7 judged the conclusions limited to one compact CNN whose zero-shot AUC is below
diameter. The user chose to add a strong public pretrained 3D model, fine-tuned end to end, on the same DLCS design.
All DLCS results of A3 (CNN arms, FMCIB frozen probe, head retraining, diameter, Lung-RADS) were known when A4 was
written; A4 is therefore a post hoc extension and will be labelled as such.

1. Model: FMCIB foundation model (Pai et al. 2024; MONAI ResNet-50, widen factor 2, 184 M parameters; public weights
   ~/paper_fm/weights/fmcib.torch), input the 50-mm FMCIB patch already extracted for DLCS (~/paper4/data/patches/
   *_fmcib.npy, same orientation as the frozen-feature extraction), global-pooled 4096-d feature, linear binary head.
2. Arm "FMCIB fine-tuned (LP-FT)": the head is initialised from the protocol FMCIB probe (StandardScaler + logistic
   regression, C = 3e-4, class-balanced) fitted on the frozen features of the same training subset (linear probing
   then fine-tuning); then all layers are trained. AdamW, learning rate 1e-5 (trunk) and 1e-4 (head), weight decay 1e-3,
   batch 16, mixed precision, class-weighted cross-entropy as for the CNN arms, 1 warm-up epoch then cosine decay,
   augmentation random flips along the three axes and random 90-degree axial rotations. Epochs
   E = round(10 * sqrt(2120 / n)) (fewer than the CNN rule because the model is ~900 times larger; fixed a priori, not
   tuned), last epoch used, no checkpoint selection. Seed 5r + f.
3. Same folds (RandomState(3000+r)), same nested subsets (RandomState(4000+10r+f)), sizes 100/200/400/800/all,
   3 repeats x 5 folds = 75 runs. Score = softmax probability of malignancy; patient score = maximum.
4. Analysis as for the head-retraining arm: cross-fitted patient AUC (mean of 3 repeats), 10,000 paired patient
   bootstrap resamples; differences against scratch, last-block, full fine-tuning, the FMCIB frozen probe, the zero-shot
   LIDC model, diameter and Lung-RADS; out-of-fold combination with log diameter (Eq. 5); diameter strata. Not part of
   the Holm family; reported as post hoc. If any run fails or diverges (training loss NaN), it is rerun once with the
   same seed and reported.

## Amendment A5 (07/12/2026, written before any A5 run; post hoc with respect to all DLCS results)

Reason: blind mock review r8 asked (i) whether an outcome-trained source model changes the result and (ii) whether the
fixed long training schedule causes the fine-tuning deficit at small sizes. All DLCS results of A3/A4 were known; A5 is
post hoc, not part of the Holm family, and will be labelled as such.

1. LUNA25 source models: the secondary-analysis full fine-tuning arm on all 2120 LUNA25 patients (train_tl.py full 1.0
   SEED, seeds 0, 1, 2) is retrained with its weights saved (WSAVE). Reproduction check: correlation of its DLCS nodule
   scores with the stored run results/runs/full_1.0_SEED.npz (reported; GPU nondeterminism allowed).
2. Arm "lunafull" on DLCS: start from LUNA25 source model (seed 5r+f mod 3), keeping its binary output layer; all layers
   trained exactly as the full fine-tuning arm (10^-4 conv, 10^-3 fully connected; same epoch rule E = round(60 sqrt(2120/n)),
   last epoch). Sizes 100/200/400/800/all, same folds/subsets, 75 runs. Comparators: the unchanged LUNA25 models
   (luna_full), full fine-tuning from LIDC, zero-shot, diameter, Lung-RADS; combination with diameter (Eq. 5).
3. Short-schedule sensitivity: arms "lastS" and "fullS" = last-block and full fine-tuning from LIDC with one quarter of the
   epochs, E = round(15 sqrt(2120/n)), sizes 100/200/400, same folds/subsets (90 runs). Compared with the same arm at the
   standard schedule, scratch and the zero-shot model.
4. Statistics as for A4 (cross-fitted patient AUC, mean of 3 repeats, 10,000 paired patient bootstrap resamples).
   Additionally (CPU, all primary arms): a two-level bootstrap that resamples the three repeats and then patients, as a
   sensitivity analysis for training-run variation.

## Amendment A6 (07/12/2026, written before any A6 run; post hoc with respect to all DLCS results)

Reason: blind mock review r10 (and r8/r9) asked for an established, publicly released malignancy model as source. Post hoc,
not part of the Holm family.

1. Model: official LUNA25 challenge 3D baseline (DIAGNijmegen/luna25-baseline-public, commit eff2776, Apache-2.0; I3D,
   12.3 M parameters, released weights results/LUNA25-baseline-3D-20250225/best_metric_model.pth, trained on LUNA25).
2. Input: the official input is a 50-mm cube at 64 px (0.78 mm), clipped to -1000..400 HU and scaled to [0, 1], repeated to 3
   channels. For DLCS we derive it from our existing 64-mm, 1-mm, same-window patches (*_cnn.npy): central 50-mm cube, trilinear
   resampling to 64^3. Preprocessing check before any DLCS run: on 600 random LUNA25 nodules, correlation and AUC of the released
   model with the official extraction (nodule blocks, extract_patch) versus our derived input (luna25_X.npy). Proceed if Pearson
   r >= 0.9; otherwise report and use the official extraction path on DLCS CT.
3. Arms on DLCS: "pubzs" = released model unchanged (deterministic, scored once); "pubft" = full fine-tuning from the released
   weights with the official optimizer settings (Adam, lr 1e-4, weight decay 5e-4, BCE-with-logits, batch 32), mixed precision,
   flips and 90-degree rotations, E = round(10 sqrt(2120/n)) epochs, last epoch, no checkpoint selection. Same folds/subsets as
   the primary arms, sizes 100/200/400/800/all, 3 repeats x 5 folds = 75 runs, seed 5r+f. Score = sigmoid output; patient
   score = maximum.
4. Analysis as for A4/A5: cross-fitted patient AUC (mean of 3 repeats), 10,000 paired patient bootstrap resamples; pubft vs
   pubzs, vs the primary arms, zero-shot LIDC, diameter, Lung-RADS; out-of-fold combination with log diameter (Eq. 5);
   two-level bootstrap as sensitivity.

## Amendment A7 (post hoc, 07/12/2026, written before its runs)

Reason: internal review noted that the A5 quarter-length schedule was applied only to the fine-tuning arms, so the comparison with scratch was asymmetric. A7 adds *scratch with the quarter-length schedule* (arm scratchS: random initialization, all layers trained at 10^-3, E = round(15·sqrt(2120/n))) at 100, 200, and 400 DLCS patients, on the same folds, subsets, and seeds (3 repeats × 5 folds × 3 sizes = 45 runs). Analysis: patient-level AUC (mean of repeats, 2000/10,000 patient bootstrap) for scratchS; differences scratchS − scratch, lastS − scratchS, fullS − scratchS, scratchS − zero-shot, scratchS − diameter. No adjustment for multiplicity. Results are reported in Online Resource 1 whatever they show.

## Amendment A8 (post hoc, 07/12/2026, written before its runs)

Reason: internal review (r11, r12) noted that (i) the fixed, untuned epoch rule may drive the comparison with the unchanged model, (ii) three repeats cannot estimate variation between training runs, and (iii) calibration and an operating point were not reported.

1. *Nested, training-only tuning* (arms scratchN, lastN, fullN). For each primary cell (arm scratch/last/full × size 100/200/400/800/all × repeat 0–2 × fold 0–4), the training subset is split into 3 inner folds by patient, stratified by cancer status (RandomState(7000 + 10r + f)). For each epoch constant c in {15, 30, 60}, the arm is trained on two inner folds with E = round(c·sqrt(2120/n_inner)) and scores the third; the pooled inner patient AUC (maximum nodule score) selects c (ties: the larger c). The arm is then retrained on the whole subset with E = round(c·sqrt(2120/n)) and scores the held-out fold. When the selected run is identical to an existing run (c = 60: standard run; c = 15: lastS/fullS/scratchS at 100–400), that run is reused. All other settings as in A3. No test data are used for selection. Analysis: as Table 2 (patient AUC, mean of 3 repeats; differences vs scratchN, zero-shot, diameter; 2000/10,000 patient bootstrap), plus the distribution of the selected c.
2. *Ten repeats* of the standard primary arms (scratch, last, full): repeats 3–9 with the A3 rules (folds RandomState(3000 + r), subsets RandomState(4000 + 10r + f), seed 5r + f, source model seed mod 3); 525 runs. Analysis: two-level bootstrap (2000 replicates, resampling the 10 repeats and then patients) for the primary comparisons, and the share of single repeats below the zero-shot model and below diameter. The primary estimates (repeats 0–2) are not replaced.
3. *Calibration and operating point* (no new training): for the primary arms, zero-shot, and the nested arms, calibration intercept and slope (logistic regression of outcome on the logit of the patient score), and sensitivity at 90% specificity, with patient bootstrap CIs. Diameter and Lung-RADS: sensitivity at 90% specificity only.
All results are reported in Online Resource 1 whatever they show; no multiplicity adjustment.
