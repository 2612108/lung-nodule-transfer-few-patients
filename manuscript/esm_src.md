## S1 Secondary analysis: LUNA25 learning curve tested on held-out NLST

LUNA25 is a public set of nodules from NLST participants (Peeters et al., LUNA25 imaging data; LUNA25 annotation data). It contains 2120 patients with 6163 nodules, 555 of them labeled malignant from the NLST outcome. The held-out NLST test set (Imaging Data Commons; NLST collection; no LUNA25 participants) took malignant lesions from NLST-Sybil (Mikhael et al.; NLST-Sybil annotations) and NLSTSeg (NLSTSeg). Benign lesions were LIDC-protocol nodules from LIDC-annot-NLST501 (LIDC-annot-NLST501) in participants without lung cancer; those within 10 mm of a cancer annotation were malignant. The set had {{nNp}} patients with {{nNn}} nodules, {{nNm}} malignant, in {{nNcp}} patients with cancer. Duplicate cancer annotations were merged within a series only. Median diameters were {{szB}} mm for benign nodules and {{szS}} and {{szG}} mm for NLST-Sybil and NLSTSeg cancers. A LIDC-protocol subset ({{nLp}} patients, {{nLn}} nodules, {{nLm}} malignant) contained only nodules marked by the same readers. Table S13 lists the LUNA25 training subsets and test sets.

Target fractions were 5%, 10%, 25%, 50%, and 100% of the 2120 LUNA25 patients (106 to 2120 patients). For each of ten subset indices, patients were randomly ordered once, and nested subsets were formed. Run k used subset k, seed k, and source model k mod 3. All arms were tested on held-out NLST at the nodule level and on its LIDC-protocol subset. A sensitivity analysis repeated the transfer arms at 5% and 10% with a random output layer and a sign check on training data. The *FMCIB probe* was a logistic regression on frozen FMCIB features (Pai et al.) fitted on the same subsets, with the regularization fixed in the protocol (C = 3 × 10^−4^). The diameter reference was the annotated diameter.

In the secondary analysis, the estimand was the mean AUC of ten single runs. A two-level bootstrap with 2000 replicates resampled runs and then patients. Patient-level AUC and diameter strata on held-out NLST used 1000 replicates, without adjustment for multiplicity. Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable (CLAIM).

All 200 main runs and 60 sensitivity runs were completed (Tables S2 to S4; Fig. S1). On held-out NLST, full fine-tuning with 106 patients reached {{n:full_0.05}}, against {{n:scratch_0.05}} from scratch ({{dSs:full_0.05}}) and {{n:zeroshot}} for the zero-shot model ({{dZs:full_0.05}}). Full fine-tuning was marginally above the zero-shot model from 212 patients ({{dZs:full_0.1}}), and both fine-tuning arms were above it from 530 patients ({{rZN}}). The annotated diameter, however, reached {{SN}}, above every model by at least {{minGap}}. On the LIDC-protocol subset, diameter reached {{sNl}} and the zero-shot model {{l:zeroshot}}; no fine-tuned model exceeded the zero-shot model ({{rZL}}). Within 10–20-mm nodules, the zero-shot model was better than scratch and fine-tuned models at most sizes, and no model exceeded it. The FMCIB probe reached {{n:fmcib_0.05}} to {{n:fmcib_1.0}} on held-out NLST, below fine-tuning at every size. With a random output layer, {{nbad}} of 20 head and last-block runs with 106 patients had an AUC below 0.75, two of them near-inverted ({{inv}}). Averaging the scores of models trained on three different subsets (an ensemble) raised the held-out NLST AUC of full fine-tuning with 106 patients to {{v1:full_0.05}}. Two lessons on method follow. Ensembles of models trained on different subsets use more patients than stated and inflate the AUC, so single runs should be reported. A randomly initialized output layer sometimes gave near-inverted solutions that a sign check on training data did not detect.

![](figs/FigS1.png)

**Fig. S1** Secondary analysis: mean single-run AUC of scratch, head retraining, last-block, and full fine-tuning against the number of LUNA25 training patients on (a) held-out NLST, nodule level, and (b) its LIDC-protocol subset. The x-axis is logarithmic. Bars are two-level bootstrap 95% confidence intervals. The dotted line and shaded band show the zero-shot model; the dashed line shows the annotated diameter

## S2 Supplementary tables

**Table S1** Patient-level AUC on DLCS within strata of patient diameter (largest annotated nodule)

{{TABLES1}}

Values are the mean AUC of three cross-fitting repeats (patient bootstrap 95% confidence intervals, 2000 resamples). Strata: below 8 mm, {{st1}}; 8 to <15 mm, {{st2}}; 15 mm or more, {{st3}}. ^b^ Differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

**Table S2** Secondary analysis: mean single-run AUC by arm and number of LUNA25 training patients

{{TABLES2}}

Values are the mean AUC of ten single runs with two-level bootstrap 95% confidence intervals (2000 replicates); SD is the standard deviation across runs on held-out NLST. Held-out NLST and its LIDC-protocol subset are at the nodule level; DLCS is at the patient level. These DLCS values are for models trained only on LUNA25; they use the two-level bootstrap of the secondary analysis, so their CIs differ slightly from Table 2 of the main text. FMCIB probe: logistic regression on frozen features of the FMCIB foundation model (regularization fixed in the protocol). Annotated diameter: nodule diameter from the expert annotation (DLCS: patient maximum). ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; FMCIB, foundation model for cancer imaging biomarkers; NLST, National Lung Screening Trial

**Table S3** Secondary analysis: transfer arms with the output-layer initialization of Amendment A1 and with a random output layer (held-out NLST)

{{TABLE3}}

A1, binary layer initialized at the source decision; random, randomly initialized binary layer with a sign check on training data (score flipped if the AUC on the run's own training patients was below 0.5). The sign check flipped {{nflip}} run (head retraining, 212 patients); this run is the one with AUC 0.50. Values are mean single-run AUC (95% CI) and the range over ten runs. ^a^ Differs from scratch at the same size (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve

**Table S4** Secondary analysis: patient-level AUC and nodule-level AUC within diameter strata on held-out NLST

{{TABLE4}}

Values are mean single-run AUC with two-level bootstrap 95% confidence intervals (1000 replicates). Patient level: patient score is the maximum nodule score; {{nNcp}} of {{nNp}} patients had cancer; annotated diameter reached {{sNp}}. Strata: {{nS1}} nodules ({{mS1}} malignant) below 10 mm and {{nS2}} ({{mS2}} malignant) at 10 to 20 mm; of {{nS3}} nodules of 20 mm or more, {{mS3}} were malignant. ^b^ Differs from the zero-shot model (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve

**Table S5** Post hoc: patient-level AUC on DLCS within Lung-RADS categories

{{TABLES5}}

Column headers give the category (patients; cancers). AUC with patient bootstrap 95% confidence intervals (2000 resamples within the category); mean over cross-fitting repeats (zero-shot: mean over three source models). 100 and all: number of DLCS training patients. Categories 4B and 4X are pooled; category 1 (8 patients, no cancer) is not shown. ^c^ Differs from diameter in the same category (95% CI of the paired difference excludes 0; not adjusted for multiplicity). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers


**Table S6** Primary family of 35 comparisons on DLCS: raw and Holm-adjusted p-values

{{TABLES6}}

Differences in patient-level AUC with 95% confidence intervals and two-sided p-values from 10,000 paired patient bootstrap resamples; sorted by raw p-value. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening


**Table S7** Post hoc: head retraining (fully connected layers only, batch-normalization statistics frozen) on DLCS

{{TABLES7}}

Patient-level AUC, mean of three cross-fitting repeats on the same folds and subsets as the primary arms; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. Last column: out-of-fold logistic combination with log diameter (Eq. 5) minus diameter alone. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening


**Table S8** Post hoc: the FMCIB foundation model on DLCS, (a) frozen features with a logistic probe and (b) end-to-end fine-tuning (Amendment A4)

{{TABLES8}}

Patient-level AUC, mean of three cross-fitting repeats on the same folds and subsets as the primary arms; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. FMCIB probe: frozen features with logistic regression. ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0). Last column: out-of-fold logistic combination with log diameter (Eq. 5) minus diameter alone. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers


**Table S9** Post hoc (Amendment A5): (a) full fine-tuning on DLCS starting from the three models trained on all 2120 LUNA25 patients; (b) last-block and full fine-tuning from the LIDC model with a quarter of the epochs, E = round(15√(2120/n)); (c) scratch with the same schedule (Amendment A7)

**a** Fine-tuning from the LUNA25-trained models

{{TABLES9}}

Patient-level AUC, mean of three cross-fitting repeats on the same folds and subsets as the primary arms; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. The unchanged LUNA25 models are the three source models (runs with seeds 0 to 2 of the ten secondary-analysis full fine-tuning runs) without DLCS training (retrained with saved weights; their DLCS scores matched the stored secondary-analysis runs, r = 1.000). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

**c** Scratch with the quarter-length schedule (Amendment A7)

{{TABLES9C}}

Short: quarter-length schedule, E = round(15√(2120/n)). Patient-level AUC, mean of three cross-fitting repeats; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. AUC, area under the receiver operating characteristic curve

**Table S10** Primary comparisons with a two-level bootstrap (Amendment A5)

{{TABLES10}}

Differences in patient-level AUC with 95% confidence intervals. Patient bootstrap: 2000 patient resamples, as in Table 2. Two-level bootstrap: 2000 replicates that resampled the three cross-fitting repeats (and the three zero-shot source models) with replacement and then patients, so that the interval also reflects variation between training runs. ^d^ 95% CI excludes 0 with one method but not the other. AUC, area under the receiver operating characteristic curve


**Table S11** All arms on DLCS: comparison with Lung-RADS and out-of-fold combination with diameter or Lung-RADS (Eq. 5)

{{TABLES11}}

Patient-level AUC differences with 95% confidence intervals (10,000 paired patient bootstrap resamples). Combined: out-of-fold logistic combination of log diameter (or Lung-RADS) and the model score, minus diameter (or Lung-RADS) alone. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers


**Table S12** Post hoc (Amendment A6): the released LUNA25 challenge baseline (I3D) on DLCS, unchanged and fully fine-tuned

{{TABLES12}}

Patient-level AUC, mean of three cross-fitting repeats on the same folds and subsets as the primary arms; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. Input: the central 50 mm of our 64-mm patch, resampled to 64^3^ voxels; on 600 LUNA25 nodules, scores from this input and the official input correlated at r = {{pbR}}. Fine-tuning: Adam, learning rate 10^−4^, weight decay 5 × 10^−4^, batch 32, flips and 90° rotations, 10√(2120/*n*) epochs. Differences from full fine-tuning of the LIDC model at the same size ranged from {{pbF}}. Two-level bootstrap differences against the unchanged model were {{pbTL}}. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening


**Table S13** Secondary analysis: LUNA25 training subsets and held-out NLST test sets

| Set | Patients | Cancer patients | Nodules | Malignant nodules | Epochs |
|---|---|---|---|---|---|
{{TABLE1}}
| Held-out NLST | {{nNp}} | {{nNcp}} | {{nNn}} | {{nNm}} | – |
| LIDC-protocol subset | {{nLp}} | – | {{nLn}} | {{nLm}} | – |

Ranges are over ten random subsets per size. NLST, National Lung Screening Trial

**Table S14** Post hoc (Amendment A8): epoch constant *c* chosen inside each training subset

{{TABLES14}}

Patient-level AUC, mean of three cross-fitting repeats on the same folds and subsets as the primary arms. For each run, *c* in {15, 30, 60} was chosen by three-fold cross-validation by patient inside the training subset (ties to the larger *c*), and the model was retrained on the whole subset with round(*c*√(2120/*n*)) epochs. Column 4 counts the 15 runs per cell that chose each *c*. Differences with 95% CIs from 10,000 paired patient bootstrap resamples. AUC, area under the receiver operating characteristic curve


**Table S15** Post hoc (Amendment A8): primary arms over ten cross-fitting repeats

{{TABLES15}}

Repeats 3 to 9 used new folds and subsets, made with the same rules as repeats 0 to 2. AUC, mean over ten repeats; differences with 95% CIs from 10,000 paired patient bootstrap resamples. A two-level bootstrap that resampled repeats and then patients gave the same significant differences. Means of repeats 0 to 2 (Table 2) differed from ten-repeat means by at most {{f3d}}. Last column, repeats whose AUC was below that of diameter


**Table S16** Post hoc (Amendment A8): sensitivity at 90% specificity and calibration

**a** In-sample operating point and calibration

{{TABLES16}}

**b** Recalibrated zero-shot model and cross-fitted thresholds (post hoc, no written amendment)

{{TABLES16B}}

(a) Patient level, mean over the three primary repeats, with 95% CIs from 2000 patient bootstrap resamples. The threshold for 90% specificity was set on the same patients, so sensitivities are optimistic. Calibration-in-the-large is the intercept of a logistic model with the model logit as offset; the slope is that of a logistic model on the model logit. Negative intercepts mean that models overestimated risk, which follows from the class-weighted training loss. In (b), for each fold, a logistic model on the zero-shot logit was fitted on the training subset and applied to the held-out fold, and the 90%-specificity threshold was set on the training subset's patients without cancer; recalibration does not change the AUC

## S3 Protocol amendments and settings of the post hoc arms

The protocol (commit 98aa337) fixed the data, training settings, arms, and analyses before any training run. Amendment A1 (commit 8da03e2) set the initialization of the new output layer after smoke tests. Amendment A2 (commit f384751) followed the first results. It made the AUC of a single training run the estimand and added the unchanged (zero-shot) model as a comparator. Amendment A3 (commit f66d88f) made the DLCS learning curve the primary analysis (main text).

Amendment A4 (commit e89680a) was written after all other DLCS results. It added end-to-end FMCIB fine-tuning on the same subsets and folds as the CNN arms, with the output layer initialized from the probe. Learning rates were 10^−5^ for the trunk and 10^−4^ for the output layer, with 10√(2120/*n*) epochs.

Amendment A5 (commit d41f318) added full fine-tuning from the three LUNA25-trained models (Table S9a). It also added last-block and full fine-tuning from the LIDC model with a quarter of the epochs, 15√(2120/*n*), for 100 to 400 patients (Table S9b). Finally, it added a two-level bootstrap that resampled repeats and then patients (Table S10). Amendment A7 (commit ba132dc) gave scratch the same quarter-length schedule at 100 to 400 patients, so that the schedule comparison was symmetric (Table S9c).

Amendment A6 (commit 5f0dfe9) added the released baseline of the LUNA25 challenge (Peeters et al., 2026), an I3D network (Carreira and Zisserman, 2017) with 12 million parameters trained on LUNA25 outcomes. Its official input is a 64-mm cube at 1-mm spacing. We took the central 50 mm of our 64-mm patch and resampled it to 64^3^ voxels. On 600 LUNA25 nodules, scores from this input and from the official input correlated at r = {{pbR}}. The model was used unchanged and fully fine-tuned with Adam (learning rate 10^−4^, weight decay 5 × 10^−4^), binary cross-entropy, batch size 32, mixed precision, random flips and 90° rotations, and 10√(2120/*n*) epochs (Table S12).

Amendment A8 (commit a7f082c) was written after review and before its runs. It (1) chose the epoch constant *c* in {15, 30, 60} by three-fold cross-validation inside each training subset, reusing identical existing runs (Table S14); (2) added seven more cross-fitting repeats of the three primary arms (Table S15); and (3) added calibration and sensitivity at 90% specificity (Table S16).

## References

{{ESMREFS}}
