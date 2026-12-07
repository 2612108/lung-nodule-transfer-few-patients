# Online Resource 1

**Fine-tuning a compact pretrained lung nodule model at a new screening site: comparison with the unchanged model and nodule size**

Biomedical Engineering Letters. Quang-Tuyen Lai, Thanh-Nghia Nguyen. Corresponding author: nghiant@hcmute.edu.vn

## S1 Secondary analysis: LUNA25 learning curve tested on held-out NLST

LUNA25 is a public set of nodules from NLST participants (Peeters et al., LUNA25 imaging data; LUNA25 annotation data). It contains 2120 patients with 6163 nodules, 555 of them labeled malignant from the NLST outcome. The held-out NLST test set (Imaging Data Commons; NLST collection; no LUNA25 participants) took malignant lesions from NLST-Sybil (Mikhael et al.; NLST-Sybil annotations) and NLSTSeg (NLSTSeg). Benign lesions were LIDC-protocol nodules from LIDC-annot-NLST501 (LIDC-annot-NLST501) in participants without lung cancer; those within 10 mm of a cancer annotation were malignant. The set had 648 patients with 2617 nodules, 745 malignant, in 347 patients with cancer. Duplicate cancer annotations were merged within a series only. Median diameters were 5 mm for benign nodules and 32 and 14 mm for NLST-Sybil and NLSTSeg cancers. A LIDC-protocol subset (356 patients, 1938 nodules, 66 malignant) contained only nodules marked by the same readers. Table S13 lists the LUNA25 training subsets and test sets.

Target fractions were 5%, 10%, 25%, 50%, and 100% of the 2120 LUNA25 patients (106 to 2120 patients). For each of ten subset indices, patients were randomly ordered once, and nested subsets were formed. Run k used subset k, seed k, and source model k mod 3. All arms were tested on held-out NLST at the nodule level and on its LIDC-protocol subset. A sensitivity analysis repeated the transfer arms at 5% and 10% with a random output layer and a sign check on training data. The *FMCIB probe* was a logistic regression on frozen FMCIB features (Pai et al.) fitted on the same subsets, with the regularization fixed in the protocol (C = 3 × 10^−4^). The diameter reference was the annotated diameter.

In the secondary analysis, the estimand was the mean AUC of ten single runs. A two-level bootstrap with 2000 replicates resampled runs and then patients. Patient-level AUC and diameter strata on held-out NLST used 1000 replicates, without adjustment for multiplicity. Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable (CLAIM).

All 200 main runs and 60 sensitivity runs were completed (Tables S2 to S4; Fig. S1). On held-out NLST, full fine-tuning with 106 patients reached 0.867, against 0.793 from scratch (+0.074) and 0.863 for the zero-shot model (+0.004). Full fine-tuning was marginally above the zero-shot model from 212 patients (+0.020), and both fine-tuning arms were above it from 530 patients (+0.043 to +0.061). The annotated diameter, however, reached 0.978 (95% CI, 0.970–0.985), above every model by at least 0.051. On the LIDC-protocol subset, diameter reached 0.950 and the zero-shot model 0.952; no fine-tuned model exceeded the zero-shot model (−0.034 to +0.010). Within 10–20-mm nodules, the zero-shot model was better than scratch and fine-tuned models at most sizes, and no model exceeded it. The FMCIB probe reached 0.827 to 0.863 on held-out NLST, below fine-tuning at every size. With a random output layer, four of 20 head and last-block runs with 106 patients had an AUC below 0.75, two of them near-inverted (AUC 0.40 and 0.41). Averaging the scores of models trained on three different subsets (an ensemble) raised the held-out NLST AUC of full fine-tuning with 106 patients to 0.904. Two lessons on method follow. Ensembles of models trained on different subsets use more patients than stated and inflate the AUC, so single runs should be reported. A randomly initialized output layer sometimes gave near-inverted solutions that a sign check on training data did not detect.

![](figs/FigS1.png)

**Fig. S1** Secondary analysis: mean single-run AUC of scratch, head retraining, last-block, and full fine-tuning against the number of LUNA25 training patients on (a) held-out NLST, nodule level, and (b) its LIDC-protocol subset. The x-axis is logarithmic. Bars are two-level bootstrap 95% confidence intervals. The dotted line and shaded band show the zero-shot model; the dashed line shows the annotated diameter

## S2 Supplementary tables

**Table S1** Patient-level AUC on DLCS within strata of patient diameter (largest annotated nodule)

| Arm | Patients | Below 8 mm | 8 to <15 mm | 15 mm or more |
|---|---|---|---|---|
| Zero-shot LIDC | 0 | 0.573 (0.482–0.659) | 0.696 (0.614–0.773) | 0.613 (0.507–0.714) |
| Diameter | 0 | 0.622 (0.536–0.709) | 0.658 (0.571–0.736) | 0.597 (0.495–0.693) |
| LUNA25 scratch | 0 | 0.595 (0.505–0.678) | 0.729 (0.657–0.796) | 0.718 (0.623–0.800)^c^ |
| LUNA25 full fine-tuning | 0 | 0.575 (0.488–0.657) | 0.698 (0.624–0.766) | 0.694 (0.600–0.779) |
| Scratch | 100 | 0.554 (0.496–0.609) | 0.578 (0.516–0.634)^b^ | 0.554 (0.489–0.618) |
|  | 200 | 0.590 (0.540–0.638) | 0.639 (0.576–0.700) | 0.608 (0.534–0.679) |
|  | 400 | 0.603 (0.550–0.657) | 0.663 (0.596–0.724) | 0.638 (0.555–0.713) |
|  | 800 | 0.568 (0.493–0.637) | 0.689 (0.611–0.757) | 0.664 (0.576–0.742) |
|  | 1290–1292 | 0.606 (0.533–0.675) | 0.712 (0.637–0.779) | 0.687 (0.592–0.773) |
| Last-block fine-tuning | 100 | 0.570 (0.504–0.631) | 0.671 (0.609–0.729) | 0.630 (0.549–0.710) |
|  | 200 | 0.596 (0.529–0.657) | 0.683 (0.612–0.747) | 0.649 (0.560–0.737) |
|  | 400 | 0.569 (0.491–0.642) | 0.683 (0.606–0.754) | 0.652 (0.557–0.740) |
|  | 800 | 0.572 (0.486–0.652) | 0.693 (0.612–0.766) | 0.677 (0.581–0.766)^b^ |
|  | 1290–1292 | 0.564 (0.478–0.647) | 0.700 (0.621–0.773) | 0.691 (0.593–0.780)^b^ |
| Full fine-tuning | 100 | 0.564 (0.502–0.625) | 0.668 (0.606–0.727) | 0.619 (0.540–0.691) |
|  | 200 | 0.587 (0.525–0.646) | 0.669 (0.604–0.734) | 0.638 (0.555–0.717) |
|  | 400 | 0.564 (0.492–0.631) | 0.683 (0.614–0.747) | 0.657 (0.572–0.736) |
|  | 800 | 0.568 (0.488–0.646) | 0.701 (0.625–0.771) | 0.695 (0.600–0.780)^b^ |
|  | 1290–1292 | 0.561 (0.479–0.642) | 0.721 (0.651–0.786) | 0.702 (0.605–0.789)^b^ |

Values are the mean AUC of three cross-fitting repeats (patient bootstrap 95% confidence intervals, 2000 resamples). Strata: below 8 mm, 1151 patients, 42 with cancer; 8 to <15 mm, 302 patients, 50 with cancer; 15 mm or more, 160 patients, 52 with cancer. ^b^ Differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

**Table S2** Secondary analysis: mean single-run AUC by arm and number of LUNA25 training patients

| Arm | Patients | Held-out NLST AUC (95% CI) | SD | LIDC-protocol subset AUC (95% CI) | DLCS AUC (95% CI) |
|---|---|---|---|---|---|
| Zero-shot LIDC | 0 | 0.863 (0.838–0.887) | 0.003 | 0.952 (0.909–0.983) | 0.762 (0.715–0.807) |
| Scratch | 106 | 0.793 (0.759–0.826)^b^ | 0.045 | 0.854 (0.794–0.904)^b^ | 0.719 (0.680–0.758)^b^ |
|  | 212 | 0.848 (0.815–0.877) | 0.041 | 0.901 (0.861–0.936)^b^ | 0.751 (0.712–0.791) |
|  | 530 | 0.903 (0.883–0.921)^b^ | 0.013 | 0.942 (0.914–0.965) | 0.781 (0.738–0.821) |
|  | 1060 | 0.920 (0.902–0.935)^b^ | 0.010 | 0.951 (0.925–0.973) | 0.786 (0.741–0.826) |
|  | 2120 | 0.927 (0.912–0.942)^b^ | 0.004 | 0.955 (0.928–0.976) | 0.788 (0.741–0.831) |
| Head retraining | 106 | 0.853 (0.807–0.889)^a^ | 0.059 | 0.928 (0.878–0.967)^a^ | 0.759 (0.714–0.802)^a^ |
|  | 212 | 0.868 (0.845–0.889) | 0.014 | 0.945 (0.909–0.975)^a^ | 0.765 (0.721–0.807) |
|  | 530 | 0.884 (0.859–0.906)^a,b^ | 0.016 | 0.955 (0.921–0.983) | 0.769 (0.723–0.812) |
|  | 1060 | 0.894 (0.872–0.914)^a,b^ | 0.008 | 0.958 (0.924–0.984) | 0.773 (0.727–0.814) |
|  | 2120 | 0.900 (0.879–0.920)^a,b^ | 0.003 | 0.961 (0.929–0.986) | 0.772 (0.726–0.815) |
| Last-block fine-tuning | 106 | 0.871 (0.846–0.893)^a^ | 0.024 | 0.932 (0.897–0.963)^a^ | 0.758 (0.714–0.801)^a^ |
|  | 212 | 0.881 (0.859–0.902)^a^ | 0.017 | 0.940 (0.908–0.967)^a^ | 0.763 (0.717–0.805) |
|  | 530 | 0.906 (0.886–0.924)^b^ | 0.012 | 0.955 (0.926–0.978)^a^ | 0.770 (0.723–0.812) |
|  | 1060 | 0.918 (0.899–0.935)^b^ | 0.009 | 0.960 (0.934–0.981)^a^ | 0.775 (0.728–0.818) |
|  | 2120 | 0.920 (0.902–0.937)^b^ | 0.004 | 0.962 (0.937–0.981) | 0.773 (0.726–0.816) |
| Full fine-tuning | 106 | 0.867 (0.843–0.889)^a^ | 0.024 | 0.918 (0.880–0.951)^a,b^ | 0.752 (0.707–0.793)^a^ |
|  | 212 | 0.883 (0.863–0.903)^a,b^ | 0.015 | 0.934 (0.904–0.961)^a^ | 0.761 (0.717–0.802) |
|  | 530 | 0.911 (0.893–0.928)^a,b^ | 0.009 | 0.949 (0.922–0.972) | 0.777 (0.731–0.819) |
|  | 1060 | 0.920 (0.902–0.936)^b^ | 0.009 | 0.956 (0.933–0.976) | 0.781 (0.736–0.823) |
|  | 2120 | 0.924 (0.906–0.940)^b^ | 0.005 | 0.960 (0.937–0.978) | 0.778 (0.732–0.821) |
| FMCIB probe | 106 | 0.827 (0.800–0.854)^a,b^ | 0.023 | 0.895 (0.842–0.934)^b^ | 0.745 (0.700–0.789) |
|  | 212 | 0.835 (0.808–0.859)^b^ | 0.020 | 0.902 (0.856–0.940)^b^ | 0.760 (0.717–0.801) |
|  | 530 | 0.854 (0.830–0.878)^a^ | 0.008 | 0.925 (0.885–0.958) | 0.777 (0.733–0.817) |
|  | 1060 | 0.860 (0.835–0.882)^a^ | 0.008 | 0.928 (0.886–0.961)^a^ | 0.783 (0.738–0.824) |
|  | 2120 | 0.863 (0.839–0.886)^a^ | 0.000 | 0.932 (0.888–0.966)^a^ | 0.785 (0.740–0.827) |
| Annotated diameter | 0 | 0.978 (0.970–0.985) | – | 0.950 (0.891–0.984) | 0.789 (0.746–0.826) |

Values are the mean AUC of ten single runs with two-level bootstrap 95% confidence intervals (2000 replicates); SD is the standard deviation across runs on held-out NLST. Held-out NLST and its LIDC-protocol subset are at the nodule level; DLCS is at the patient level. These DLCS values are for models trained only on LUNA25; they use the two-level bootstrap of the secondary analysis, so their CIs differ slightly from Table 2 of the main text. FMCIB probe: logistic regression on frozen features of the FMCIB foundation model (regularization fixed in the protocol). Annotated diameter: nodule diameter from the expert annotation (DLCS: patient maximum). ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; FMCIB, foundation model for cancer imaging biomarkers; NLST, National Lung Screening Trial

**Table S3** Secondary analysis: transfer arms with the output-layer initialization of Amendment A1 and with a random output layer (held-out NLST)

| Arm | Output layer | 106 patients | 212 patients |
|---|---|---|---|
| Head retraining | A1 | 0.853 (0.807–0.889)^a^; 0.69 to 0.90 | 0.868 (0.845–0.889); 0.85 to 0.90 |
|  | Random | 0.808 (0.703–0.878); 0.41 to 0.90 | 0.830 (0.746–0.883); 0.50 to 0.89 |
| Last-block fine-tuning | A1 | 0.871 (0.846–0.893)^a^; 0.82 to 0.90 | 0.881 (0.859–0.902)^a^; 0.85 to 0.90 |
|  | Random | 0.813 (0.705–0.882); 0.40 to 0.90 | 0.878 (0.855–0.900)^a^; 0.83 to 0.90 |
| Full fine-tuning | A1 | 0.867 (0.843–0.889)^a^; 0.82 to 0.89 | 0.883 (0.863–0.903)^a^; 0.86 to 0.90 |
|  | Random | 0.849 (0.818–0.876)^a^; 0.79 to 0.89 | 0.879 (0.857–0.900)^a^; 0.85 to 0.90 |
| Scratch | Random | 0.793 (0.759–0.826); 0.71 to 0.85 | 0.848 (0.815–0.877); 0.78 to 0.90 |

A1, binary layer initialized at the source decision; random, randomly initialized binary layer with a sign check on training data (score flipped if the AUC on the run's own training patients was below 0.5). The sign check flipped one run (head retraining, 212 patients); this run is the one with AUC 0.50. Values are mean single-run AUC (95% CI) and the range over ten runs. ^a^ Differs from scratch at the same size (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve

**Table S4** Secondary analysis: patient-level AUC and nodule-level AUC within diameter strata on held-out NLST

| Arm | Patients | Patient level | Below 10 mm | 10 to 20 mm |
|---|---|---|---|---|
| Zero-shot LIDC | 0 | 0.845 (0.813–0.877) | 0.781 (0.716–0.840) | 0.850 (0.796–0.897) |
| Scratch | 106 | 0.708 (0.646–0.759)^b^ | 0.707 (0.639–0.767) | 0.681 (0.623–0.736)^b^ |
|  | 212 | 0.778 (0.733–0.819)^b^ | 0.777 (0.718–0.830) | 0.705 (0.652–0.759)^b^ |
|  | 530 | 0.853 (0.824–0.880) | 0.835 (0.789–0.875)^b^ | 0.765 (0.710–0.818)^b^ |
|  | 1060 | 0.874 (0.847–0.899)^b^ | 0.856 (0.812–0.894)^b^ | 0.798 (0.747–0.849)^b^ |
|  | 2120 | 0.881 (0.854–0.905)^b^ | 0.869 (0.829–0.904)^b^ | 0.802 (0.751–0.853) |
| Last-block fine-tuning | 106 | 0.827 (0.793–0.860) | 0.790 (0.725–0.849) | 0.790 (0.729–0.844)^b^ |
|  | 212 | 0.842 (0.812–0.872) | 0.805 (0.743–0.858) | 0.785 (0.728–0.842)^b^ |
|  | 530 | 0.866 (0.837–0.894) | 0.831 (0.771–0.879)^b^ | 0.806 (0.750–0.858)^b^ |
|  | 1060 | 0.879 (0.851–0.906)^b^ | 0.846 (0.791–0.888)^b^ | 0.824 (0.770–0.875) |
|  | 2120 | 0.878 (0.850–0.904)^b^ | 0.850 (0.801–0.891)^b^ | 0.824 (0.775–0.875) |
| Full fine-tuning | 106 | 0.816 (0.782–0.850) | 0.772 (0.700–0.834) | 0.781 (0.722–0.833)^b^ |
|  | 212 | 0.840 (0.811–0.867) | 0.798 (0.737–0.849) | 0.778 (0.723–0.830)^b^ |
|  | 530 | 0.870 (0.842–0.896)^b^ | 0.834 (0.782–0.878)^b^ | 0.794 (0.739–0.847)^b^ |
|  | 1060 | 0.875 (0.848–0.902)^b^ | 0.850 (0.801–0.890)^b^ | 0.798 (0.743–0.850)^b^ |
|  | 2120 | 0.879 (0.852–0.905)^b^ | 0.862 (0.817–0.900)^b^ | 0.803 (0.751–0.854) |

Values are mean single-run AUC with two-level bootstrap 95% confidence intervals (1000 replicates). Patient level: patient score is the maximum nodule score; 347 of 648 patients had cancer; annotated diameter reached 0.948 (95% CI, 0.932–0.963). Strata: 1873 nodules (86 malignant) below 10 mm and 276 (198 malignant) at 10 to 20 mm; of 468 nodules of 20 mm or more, 461 were malignant. ^b^ Differs from the zero-shot model (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve

**Table S5** Post hoc: patient-level AUC on DLCS within Lung-RADS categories

| Score | 2 (902; 24) | 3 (277; 14) | 4A (227; 27) | 4B/4X (199; 79) |
|---|---|---|---|---|
| Diameter | 0.608 (0.499–0.718) | 0.537 (0.336–0.716) | 0.569 (0.449–0.683) | 0.554 (0.473–0.633) |
| Zero-shot LIDC | 0.497 (0.386–0.608) | 0.520 (0.346–0.686) | 0.602 (0.486–0.716) | 0.586 (0.506–0.669) |
| Scratch, 100 | 0.543 (0.451–0.628) | 0.558 (0.485–0.639) | 0.492 (0.410–0.574) | 0.568 (0.515–0.619) |
| Scratch, all | 0.575 (0.485–0.664) | 0.609 (0.444–0.757) | 0.587 (0.481–0.691) | 0.664 (0.592–0.736)^c^ |
| Last-block, 100 | 0.514 (0.425–0.603) | 0.569 (0.461–0.675) | 0.596 (0.498–0.689) | 0.611 (0.547–0.675) |
| Last-block, all | 0.494 (0.389–0.596)^c^ | 0.562 (0.394–0.720) | 0.608 (0.493–0.718) | 0.643 (0.563–0.719) |
| Full, 100 | 0.539 (0.449–0.621) | 0.547 (0.443–0.654) | 0.586 (0.492–0.679) | 0.618 (0.557–0.678) |
| Full, all | 0.513 (0.404–0.618) | 0.554 (0.391–0.705) | 0.604 (0.489–0.715) | 0.672 (0.596–0.743)^c^ |
| FMCIB probe, 100 | 0.564 (0.484–0.642) | 0.589 (0.492–0.682) | 0.593 (0.507–0.679) | 0.625 (0.567–0.684) |
| FMCIB probe, all | 0.585 (0.474–0.697) | 0.572 (0.409–0.722) | 0.656 (0.545–0.767) | 0.684 (0.609–0.759)^c^ |

Column headers give the category (patients; cancers). AUC with patient bootstrap 95% confidence intervals (2000 resamples within the category); mean over cross-fitting repeats (zero-shot: mean over three source models). 100 and all: number of DLCS training patients. Categories 4B and 4X are pooled; category 1 (8 patients, no cancer) is not shown. ^c^ Differs from diameter in the same category (95% CI of the paired difference excludes 0; not adjusted for multiplicity). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers


**Table S6** Primary family of 35 comparisons on DLCS: raw and Holm-adjusted p-values

| Comparison | Difference (95% CI) | Raw p | Holm-adjusted p |
|---|---|---|---|
| Last-block, 100 patients, minus scratch | +0.098 (0.063 to 0.133) | <0.001 | 0.007 |
| Full, 100 patients, minus scratch | +0.081 (0.051 to 0.112) | <0.001 | 0.007 |
| Scratch, 100 patients, minus diameter | −0.150 (−0.193 to −0.106) | <0.001 | 0.007 |
| Full, 100 patients, minus diameter | −0.069 (−0.104 to −0.034) | <0.001 | 0.007 |
| Last-block, 200 patients, minus scratch | +0.056 (0.026 to 0.085) | <0.001 | 0.007 |
| Scratch, 200 patients, minus diameter | −0.075 (−0.110 to −0.040) | <0.001 | 0.007 |
| Last-block, 100 patients, minus diameter | −0.052 (−0.085 to −0.021) | 0.001 | 0.041 |
| Full, 200 patients, minus scratch | +0.040 (0.012 to 0.067) | 0.004 | 0.112 |
| Full, 100 patients, minus zero-shot | −0.043 (−0.072 to −0.012) | 0.005 | 0.140 |
| Full, 200 patients, minus diameter | −0.035 (−0.065 to −0.006) | 0.017 | 0.447 |
| Scratch, 400 patients, minus diameter | −0.036 (−0.068 to −0.005) | 0.024 | 0.610 |
| Last-block, 100 patients, minus zero-shot | −0.026 (−0.049 to −0.002) | 0.037 | 0.898 |
| Full, 400 patients, minus diameter | −0.027 (−0.055 to −0.001) | 0.043 | 0.984 |
| Full, all patients, minus zero-shot | +0.017 (−0.001 to 0.038) | 0.074 | 1.000 |
| Last-block, 400 patients, minus diameter | −0.022 (−0.049 to 0.004) | 0.103 | 1.000 |
| Scratch, 800 patients, minus diameter | −0.019 (−0.043 to 0.004) | 0.108 | 1.000 |
| Last-block, 200 patients, minus diameter | −0.019 (−0.045 to 0.006) | 0.143 | 1.000 |
| Full, 800 patients, minus zero-shot | +0.014 (−0.004 to 0.035) | 0.145 | 1.000 |
| Last-block, all patients, minus zero-shot | +0.013 (−0.005 to 0.031) | 0.159 | 1.000 |
| Last-block, 800 patients, minus zero-shot | +0.012 (−0.006 to 0.030) | 0.175 | 1.000 |
| Last-block, all patients, minus scratch | −0.013 (−0.035 to 0.007) | 0.216 | 1.000 |
| Last-block, 800 patients, minus diameter | −0.015 (−0.039 to 0.008) | 0.225 | 1.000 |
| Last-block, all patients, minus diameter | −0.014 (−0.038 to 0.008) | 0.235 | 1.000 |
| Full, 800 patients, minus diameter | −0.012 (−0.036 to 0.010) | 0.304 | 1.000 |
| Last-block, 400 patients, minus scratch | +0.014 (−0.015 to 0.043) | 0.336 | 1.000 |
| Full, all patients, minus scratch | −0.009 (−0.029 to 0.010) | 0.382 | 1.000 |
| Full, all patients, minus diameter | −0.009 (−0.031 to 0.011) | 0.389 | 1.000 |
| Last-block, 200 patients, minus zero-shot | +0.007 (−0.011 to 0.027) | 0.427 | 1.000 |
| Full, 400 patients, minus scratch | +0.009 (−0.017 to 0.034) | 0.494 | 1.000 |
| Full, 200 patients, minus zero-shot | −0.009 (−0.033 to 0.016) | 0.500 | 1.000 |
| Full, 800 patients, minus scratch | +0.007 (−0.014 to 0.027) | 0.500 | 1.000 |
| Last-block, 400 patients, minus zero-shot | +0.005 (−0.013 to 0.023) | 0.569 | 1.000 |
| Last-block, 800 patients, minus scratch | +0.004 (−0.018 to 0.025) | 0.681 | 1.000 |
| Scratch, all patients, minus diameter | −0.001 (−0.024 to 0.022) | 0.961 | 1.000 |
| Full, 400 patients, minus zero-shot | −0.001 (−0.023 to 0.022) | 0.976 | 1.000 |

Differences in patient-level AUC with 95% confidence intervals and two-sided p-values from 10,000 paired patient bootstrap resamples; sorted by raw p-value. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening


**Table S7** Post hoc: head retraining (fully connected layers only, batch-normalization statistics frozen) on DLCS

| Patients | AUC (95% CI) | vs scratch | vs last-block | vs zero-shot | vs diameter | Combined with diameter, minus diameter |
|---|---|---|---|---|---|---|
| 100 | 0.738 (0.698–0.775) | +0.099 (0.062 to 0.136) | +0.001 (−0.012 to 0.014) | −0.024 (−0.044 to −0.004) | −0.051 (−0.083 to −0.020) | +0.003 (−0.009 to 0.014) |
| 200 | 0.766 (0.725–0.804) | +0.052 (0.020 to 0.084) | −0.004 (−0.014 to 0.006) | +0.004 (−0.014 to 0.022) | −0.023 (−0.049 to 0.003) | +0.006 (−0.004 to 0.016) |
| 400 | 0.766 (0.722–0.808) | +0.013 (−0.017 to 0.044) | −0.001 (−0.009 to 0.008) | +0.004 (−0.008 to 0.017) | −0.022 (−0.049 to 0.003) | +0.002 (−0.010 to 0.013) |
| 800 | 0.768 (0.722–0.811) | −0.002 (−0.027 to 0.022) | −0.006 (−0.015 to 0.002) | +0.006 (−0.007 to 0.019) | −0.021 (−0.046 to 0.003) | −0.001 (−0.013 to 0.011) |
| 1290–1292 | 0.769 (0.723–0.812) | −0.019 (−0.044 to 0.004) | −0.006 (−0.015 to 0.003) | +0.007 (−0.007 to 0.021) | −0.020 (−0.045 to 0.003) | −0.001 (−0.014 to 0.010) |

Patient-level AUC, mean of three cross-fitting repeats on the same folds and subsets as the primary arms; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. Last column: out-of-fold logistic combination with log diameter (Eq. 5) minus diameter alone. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening


**Table S8** Post hoc: the FMCIB foundation model on DLCS, (a) frozen features with a logistic probe and (b) end-to-end fine-tuning (Amendment A4)

**a** Frozen FMCIB features with a logistic probe

| Patients | AUC (95% CI) | vs scratch | vs zero-shot | vs diameter |
|---|---|---|---|---|
| 100 | 0.716 (0.680–0.751)^a,b,c^ | +0.078 (0.042 to 0.112) | −0.046 (−0.083 to −0.007) | −0.072 (−0.109 to −0.037) |
| 200 | 0.769 (0.731–0.806)^a^ | +0.055 (0.023 to 0.088) | +0.007 (−0.030 to 0.046) | −0.020 (−0.056 to 0.017) |
| 400 | 0.781 (0.740–0.819) | +0.028 (−0.005 to 0.061) | +0.018 (−0.018 to 0.057) | −0.008 (−0.044 to 0.027) |
| 800 | 0.778 (0.734–0.820) | +0.008 (−0.025 to 0.041) | +0.016 (−0.021 to 0.055) | −0.011 (−0.046 to 0.024) |
| 1290–1292 | 0.777 (0.733–0.819) | −0.011 (−0.042 to 0.020) | +0.015 (−0.022 to 0.054) | −0.012 (−0.046 to 0.022) |

**b** End-to-end fine-tuning (Amendment A4)

| Patients | AUC (95% CI) | vs last-block | vs FMCIB probe | vs zero-shot | vs diameter | Combined with diameter, minus diameter |
|---|---|---|---|---|---|---|
| 100 | 0.670 (0.633–0.707) | −0.066 (−0.099 to −0.033) | −0.046 (−0.072 to −0.020) | −0.092 (−0.132 to −0.050) | −0.118 (−0.159 to −0.077) | +0.000 (−0.010 to 0.010) |
| 200 | 0.709 (0.671–0.746) | −0.061 (−0.094 to −0.028) | −0.060 (−0.085 to −0.035) | −0.053 (−0.093 to −0.012) | −0.080 (−0.118 to −0.041) | +0.002 (−0.010 to 0.014) |
| 400 | 0.737 (0.696–0.775) | −0.030 (−0.063 to 0.003) | −0.044 (−0.073 to −0.015) | −0.025 (−0.060 to 0.012) | −0.052 (−0.088 to −0.016) | +0.001 (−0.015 to 0.017) |
| 800 | 0.755 (0.713–0.795) | −0.019 (−0.049 to 0.011) | −0.023 (−0.051 to 0.005) | −0.007 (−0.041 to 0.028) | −0.033 (−0.066 to −0.001) | +0.002 (−0.016 to 0.019) |
| 1290–1292 | 0.776 (0.734–0.817) | +0.002 (−0.025 to 0.029) | −0.001 (−0.028 to 0.027) | +0.014 (−0.018 to 0.047) | −0.012 (−0.044 to 0.018) | +0.007 (−0.013 to 0.024) |

Patient-level AUC, mean of three cross-fitting repeats on the same folds and subsets as the primary arms; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. FMCIB probe: frozen features with logistic regression. ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0). Last column: out-of-fold logistic combination with log diameter (Eq. 5) minus diameter alone. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers


**Table S9** Post hoc (Amendment A5): (a) full fine-tuning on DLCS starting from the three models trained on all 2120 LUNA25 patients; (b) last-block and full fine-tuning from the LIDC model with a quarter of the epochs, E = round(15√(2120/n)); (c) scratch with the same schedule (Amendment A7)

**a** Fine-tuning from the LUNA25-trained models

| Patients | AUC (95% CI) | vs unchanged LUNA25 models | vs LIDC full fine-tuning | vs zero-shot | vs diameter | vs Lung-RADS | Combined with diameter, minus diameter |
|---|---|---|---|---|---|---|---|
| 100 | 0.741 (0.704–0.776) | −0.036 (−0.063 to −0.008) | +0.021 (0.001 to 0.041) | −0.021 (−0.053 to 0.011) | −0.048 (−0.079 to −0.016) | −0.068 (−0.100 to −0.034) | +0.007 (−0.007 to 0.020) |
| 200 | 0.764 (0.725–0.800) | −0.013 (−0.037 to 0.011) | +0.010 (−0.006 to 0.026) | +0.002 (−0.027 to 0.031) | −0.025 (−0.055 to 0.004) | −0.045 (−0.079 to −0.011) | +0.008 (−0.005 to 0.022) |
| 400 | 0.777 (0.737–0.816) | +0.001 (−0.019 to 0.022) | +0.016 (0.001 to 0.032) | +0.015 (−0.011 to 0.043) | −0.011 (−0.038 to 0.015) | −0.031 (−0.062 to 0.000) | +0.009 (−0.007 to 0.024) |
| 800 | 0.782 (0.738–0.822) | +0.005 (−0.013 to 0.023) | +0.005 (−0.007 to 0.017) | +0.020 (−0.003 to 0.045) | −0.007 (−0.029 to 0.015) | −0.027 (−0.056 to 0.001) | +0.006 (−0.009 to 0.020) |
| 1290–1292 | 0.785 (0.741–0.826) | +0.008 (−0.007 to 0.024) | +0.006 (−0.004 to 0.016) | +0.023 (0.001 to 0.046) | −0.004 (−0.024 to 0.017) | −0.024 (−0.052 to 0.004) | +0.006 (−0.008 to 0.020) |

**b** Quarter-length schedule

| Arm | Patients | AUC (95% CI) | vs standard schedule | vs scratch | vs zero-shot |
|---|---|---|---|---|---|
| Last-block | 100 | 0.755 (0.713–0.794) | +0.018 (0.007 to 0.030) | +0.116 (0.078 to 0.155) | −0.007 (−0.024 to 0.009) |
| Last-block | 200 | 0.770 (0.726–0.810) | +0.000 (−0.009 to 0.010) | +0.056 (0.022 to 0.090) | +0.008 (−0.004 to 0.020) |
| Last-block | 400 | 0.765 (0.720–0.807) | −0.002 (−0.011 to 0.007) | +0.012 (−0.019 to 0.044) | +0.003 (−0.009 to 0.015) |
| Full | 100 | 0.744 (0.703–0.783) | +0.025 (0.009 to 0.041) | +0.106 (0.068 to 0.143) | −0.018 (−0.039 to 0.004) |
| Full | 200 | 0.768 (0.726–0.807) | +0.014 (0.001 to 0.029) | +0.054 (0.021 to 0.086) | +0.006 (−0.010 to 0.022) |
| Full | 400 | 0.765 (0.720–0.807) | +0.004 (−0.009 to 0.015) | +0.012 (−0.017 to 0.042) | +0.003 (−0.012 to 0.018) |

Patient-level AUC, mean of three cross-fitting repeats on the same folds and subsets as the primary arms; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. The unchanged LUNA25 models are the three source models (runs with seeds 0 to 2 of the ten secondary-analysis full fine-tuning runs) without DLCS training (retrained with saved weights; their DLCS scores matched the stored secondary-analysis runs, r = 1.000). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

**c** Scratch with the quarter-length schedule (Amendment A7)

| Patients | Short-schedule scratch, AUC (95% CI) | vs standard scratch | Short last-block minus short scratch | Short full minus short scratch | vs zero-shot | vs diameter |
|---|---|---|---|---|---|---|
| 100 | 0.632 (0.597–0.666) | −0.007 (−0.031 to 0.018) | +0.123 (0.089 to 0.157) | +0.112 (0.079 to 0.146) | −0.130 (−0.168 to −0.091) | −0.157 (−0.195 to −0.118) |
| 200 | 0.689 (0.653–0.724) | −0.025 (−0.048 to −0.001) | +0.081 (0.045 to 0.116) | +0.079 (0.045 to 0.113) | −0.073 (−0.113 to −0.033) | −0.100 (−0.134 to −0.065) |
| 400 | 0.709 (0.672–0.746) | −0.044 (−0.068 to −0.019) | +0.056 (0.022 to 0.091) | +0.056 (0.022 to 0.089) | −0.053 (−0.089 to −0.016) | −0.079 (−0.112 to −0.048) |

Short: quarter-length schedule, E = round(15√(2120/n)). Patient-level AUC, mean of three cross-fitting repeats; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. AUC, area under the receiver operating characteristic curve

**Table S10** Primary comparisons with a two-level bootstrap (Amendment A5)

| Comparison | Patients | Patient bootstrap (Table 2) | Two-level bootstrap |
|---|---|---|---|
| Last-block vs scratch | 100 | +0.098 (0.064 to 0.132) | +0.098 (0.048 to 0.153) |
| Last-block vs zero-shot | 100 | −0.026 (−0.049 to −0.004) | −0.026 (−0.058 to 0.008) ^d^ |
| Full vs scratch | 100 | +0.081 (0.050 to 0.112) | +0.081 (0.033 to 0.128) |
| Full vs zero-shot | 100 | −0.043 (−0.072 to −0.014) | −0.043 (−0.079 to −0.005) |
| Scratch vs diameter | 100 | −0.150 (−0.193 to −0.107) | −0.150 (−0.201 to −0.099) |
| Last-block vs diameter | 100 | −0.052 (−0.085 to −0.020) | −0.052 (−0.092 to −0.013) |
| Full vs diameter | 100 | −0.069 (−0.104 to −0.034) | −0.069 (−0.109 to −0.029) |
| Last-block vs scratch | 200 | +0.056 (0.026 to 0.085) | +0.056 (0.019 to 0.092) |
| Last-block vs zero-shot | 200 | +0.007 (−0.011 to 0.027) | +0.007 (−0.017 to 0.036) |
| Full vs scratch | 200 | +0.040 (0.012 to 0.067) | +0.040 (0.002 to 0.080) |
| Full vs zero-shot | 200 | −0.009 (−0.034 to 0.016) | −0.009 (−0.043 to 0.028) |
| Scratch vs diameter | 200 | −0.075 (−0.109 to −0.041) | −0.075 (−0.115 to −0.035) |
| Last-block vs diameter | 200 | −0.019 (−0.046 to 0.006) | −0.019 (−0.049 to 0.012) |
| Full vs diameter | 200 | −0.035 (−0.064 to −0.006) | −0.035 (−0.072 to 0.003) ^d^ |
| Last-block vs scratch | 400 | +0.014 (−0.014 to 0.043) | +0.014 (−0.024 to 0.052) |
| Last-block vs zero-shot | 400 | +0.005 (−0.013 to 0.023) | +0.005 (−0.016 to 0.029) |
| Full vs scratch | 400 | +0.009 (−0.016 to 0.034) | +0.009 (−0.030 to 0.046) |
| Full vs zero-shot | 400 | −0.001 (−0.022 to 0.023) | −0.001 (−0.028 to 0.029) |
| Scratch vs diameter | 400 | −0.036 (−0.068 to −0.003) | −0.036 (−0.074 to −0.0003) |
| Last-block vs diameter | 400 | −0.022 (−0.049 to 0.004) | −0.022 (−0.051 to 0.006) |
| Full vs diameter | 400 | −0.027 (−0.055 to −0.001) | −0.027 (−0.061 to 0.004) ^d^ |
| Last-block vs scratch | 800 | +0.004 (−0.017 to 0.026) | +0.004 (−0.021 to 0.029) |
| Last-block vs zero-shot | 800 | +0.012 (−0.006 to 0.031) | +0.012 (−0.007 to 0.032) |
| Full vs scratch | 800 | +0.007 (−0.014 to 0.027) | +0.007 (−0.017 to 0.030) |
| Full vs zero-shot | 800 | +0.014 (−0.005 to 0.036) | +0.014 (−0.006 to 0.036) |
| Scratch vs diameter | 800 | −0.019 (−0.042 to 0.004) | −0.019 (−0.046 to 0.006) |
| Last-block vs diameter | 800 | −0.015 (−0.039 to 0.009) | −0.015 (−0.039 to 0.009) |
| Full vs diameter | 800 | −0.012 (−0.035 to 0.010) | −0.012 (−0.035 to 0.011) |
| Last-block vs scratch | all | −0.013 (−0.034 to 0.008) | −0.013 (−0.039 to 0.014) |
| Last-block vs zero-shot | all | +0.013 (−0.005 to 0.031) | +0.013 (−0.009 to 0.035) |
| Full vs scratch | all | −0.009 (−0.028 to 0.010) | −0.009 (−0.032 to 0.015) |
| Full vs zero-shot | all | +0.017 (−0.002 to 0.038) | +0.017 (−0.005 to 0.040) |
| Scratch vs diameter | all | −0.001 (−0.025 to 0.023) | −0.001 (−0.026 to 0.024) |
| Last-block vs diameter | all | −0.014 (−0.037 to 0.010) | −0.014 (−0.040 to 0.011) |
| Full vs diameter | all | −0.009 (−0.031 to 0.012) | −0.009 (−0.033 to 0.012) |

Differences in patient-level AUC with 95% confidence intervals. Patient bootstrap: 2000 patient resamples, as in Table 2. Two-level bootstrap: 2000 replicates that resampled the three cross-fitting repeats (and the three zero-shot source models) with replacement and then patients, so that the interval also reflects variation between training runs. ^d^ 95% CI excludes 0 with one method but not the other. AUC, area under the receiver operating characteristic curve


**Table S11** All arms on DLCS: comparison with Lung-RADS and out-of-fold combination with diameter or Lung-RADS (Eq. 5)

| Arm | Patients | vs Lung-RADS | Combined with diameter, minus diameter | Combined with Lung-RADS, minus Lung-RADS |
|---|---|---|---|---|
| Scratch | 100 | −0.170 (−0.211 to −0.127) | +0.000 (−0.007 to 0.007) | −0.003 (−0.012 to 0.006) |
| Scratch | 200 | −0.095 (−0.133 to −0.055) | +0.006 (−0.004 to 0.015) | +0.006 (−0.001 to 0.013) |
| Scratch | 400 | −0.056 (−0.092 to −0.018) | +0.007 (−0.004 to 0.018) | +0.008 (0.000 to 0.016) |
| Scratch | 800 | −0.039 (−0.069 to −0.010) | −0.001 (−0.013 to 0.010) | +0.001 (−0.009 to 0.012) |
| Scratch | all | −0.021 (−0.051 to 0.009) | +0.008 (−0.006 to 0.022) | +0.007 (−0.002 to 0.018) |
| Last-block | 100 | −0.072 (−0.104 to −0.040) | +0.003 (−0.010 to 0.015) | −0.001 (−0.011 to 0.008) |
| Last-block | 200 | −0.039 (−0.070 to −0.010) | +0.010 (−0.001 to 0.020) | +0.003 (−0.005 to 0.012) |
| Last-block | 400 | −0.042 (−0.072 to −0.013) | +0.004 (−0.008 to 0.015) | −0.001 (−0.011 to 0.009) |
| Last-block | 800 | −0.035 (−0.064 to −0.007) | +0.003 (−0.011 to 0.015) | −0.001 (−0.012 to 0.010) |
| Last-block | all | −0.034 (−0.063 to −0.006) | +0.002 (−0.011 to 0.014) | −0.002 (−0.013 to 0.009) |
| Full | 100 | −0.089 (−0.125 to −0.054) | +0.003 (−0.009 to 0.015) | +0.003 (−0.006 to 0.012) |
| Full | 200 | −0.055 (−0.089 to −0.022) | +0.008 (−0.003 to 0.020) | +0.007 (−0.002 to 0.015) |
| Full | 400 | −0.047 (−0.081 to −0.016) | +0.003 (−0.010 to 0.016) | +0.003 (−0.006 to 0.013) |
| Full | 800 | −0.032 (−0.062 to −0.004) | +0.004 (−0.011 to 0.017) | +0.002 (−0.010 to 0.013) |
| Full | all | −0.029 (−0.059 to −0.000) | +0.003 (−0.012 to 0.016) | +0.002 (−0.010 to 0.013) |
| FMCIB probe | 100 | −0.092 (−0.129 to −0.056) | +0.008 (−0.004 to 0.020) | +0.005 (−0.003 to 0.014) |
| FMCIB probe | 200 | −0.040 (−0.076 to −0.003) | +0.020 (0.002 to 0.038) | +0.015 (0.004 to 0.027) |
| FMCIB probe | 400 | −0.028 (−0.065 to 0.008) | +0.022 (0.004 to 0.040) | +0.016 (0.004 to 0.028) |
| FMCIB probe | 800 | −0.030 (−0.068 to 0.006) | +0.014 (−0.004 to 0.032) | +0.012 (−0.001 to 0.026) |
| FMCIB probe | all | −0.032 (−0.069 to 0.006) | +0.012 (−0.007 to 0.030) | +0.011 (−0.003 to 0.026) |

Patient-level AUC differences with 95% confidence intervals (10,000 paired patient bootstrap resamples). Combined: out-of-fold logistic combination of log diameter (or Lung-RADS) and the model score, minus diameter (or Lung-RADS) alone. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers


**Table S12** Post hoc (Amendment A6): the released LUNA25 challenge baseline (I3D) on DLCS, unchanged and fully fine-tuned

| Patients | AUC (95% CI) | vs unchanged | vs zero-shot | vs diameter | vs Lung-RADS | Combined with diameter, minus diameter |
|---|---|---|---|---|---|---|
| 0 (unchanged) | 0.776 (0.731–0.817) | – | +0.014 (−0.028 to 0.055) | −0.013 (−0.050 to 0.023) | −0.033 (−0.075 to 0.008) | +0.013 (−0.006 to 0.032) |
| 100 | 0.644 (0.608–0.679) | −0.132 (−0.171 to −0.093) | −0.119 (−0.161 to −0.076) | −0.145 (−0.186 to −0.105) | −0.165 (−0.206 to −0.124) | +0.000 (−0.007 to 0.008) |
| 200 | 0.707 (0.669–0.745) | −0.069 (−0.105 to −0.031) | −0.055 (−0.098 to −0.012) | −0.081 (−0.123 to −0.041) | −0.101 (−0.143 to −0.060) | +0.007 (−0.004 to 0.019) |
| 400 | 0.716 (0.678–0.752) | −0.060 (−0.097 to −0.023) | −0.046 (−0.087 to −0.005) | −0.073 (−0.112 to −0.035) | −0.093 (−0.134 to −0.052) | +0.009 (−0.004 to 0.022) |
| 800 | 0.737 (0.695–0.776) | −0.039 (−0.073 to −0.005) | −0.026 (−0.061 to 0.011) | −0.052 (−0.086 to −0.019) | −0.072 (−0.110 to −0.035) | +0.005 (−0.008 to 0.017) |
| 1290–1292 | 0.767 (0.726–0.806) | −0.009 (−0.040 to 0.023) | +0.005 (−0.028 to 0.038) | −0.021 (−0.050 to 0.006) | −0.041 (−0.075 to −0.009) | +0.007 (−0.005 to 0.018) |

Patient-level AUC, mean of three cross-fitting repeats on the same folds and subsets as the primary arms; differences with 95% confidence intervals from 10,000 paired patient bootstrap resamples. Input: the central 50 mm of our 64-mm patch, resampled to 64^3^ voxels; on 600 LUNA25 nodules, scores from this input and the official input correlated at r = 0.978. Fine-tuning: Adam, learning rate 10^−4^, weight decay 5 × 10^−4^, batch 32, flips and 90° rotations, 10√(2120/*n*) epochs. Differences from full fine-tuning of the LIDC model at the same size ranged from −0.076 to −0.012. Two-level bootstrap differences against the unchanged model were 100 patients, −0.132 (95% CI, −0.181 to −0.085); 200 patients, −0.069 (95% CI, −0.125 to −0.019); 400 patients, −0.060 (95% CI, −0.114 to −0.009); 800 patients, −0.039 (95% CI, −0.084 to 0.004); 1290–1292 patients, −0.009 (95% CI, −0.045 to 0.027). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening


**Table S13** Secondary analysis: LUNA25 training subsets and held-out NLST test sets

| Set | Patients | Cancer patients | Nodules | Malignant nodules | Epochs |
|---|---|---|---|---|---|
| LUNA25 5% | 106 | – | 281–372 | 12–42 | 268 |
| LUNA25 10% | 212 | – | 574–720 | 36–75 | 190 |
| LUNA25 25% | 530 | – | 1503–1649 | 127–159 | 120 |
| LUNA25 50% | 1060 | – | 3015–3201 | 264–312 | 85 |
| LUNA25 100% | 2120 | – | 6163 | 555 | 60 |
| Held-out NLST | 648 | 347 | 2617 | 745 | – |
| LIDC-protocol subset | 356 | – | 1938 | 66 | – |

Ranges are over ten random subsets per size. NLST, National Lung Screening Trial

## S3 Protocol amendments and settings of the post hoc arms

The protocol (commit 98aa337) fixed the data, training settings, arms, and analyses before any training run. Amendment A1 (commit 8da03e2) set the initialization of the new output layer after smoke tests. Amendment A2 (commit f384751) followed the first results. It made the AUC of a single training run the estimand and added the unchanged (zero-shot) model as a comparator. Amendment A3 (commit f66d88f) made the DLCS learning curve the primary analysis (main text).

Amendment A4 (commit e89680a) was written after all other DLCS results. It added end-to-end FMCIB fine-tuning on the same subsets and folds as the CNN arms, with the output layer initialized from the probe. Learning rates were 10^−5^ for the trunk and 10^−4^ for the output layer, with 10√(2120/*n*) epochs.

Amendment A5 (commit d41f318) added full fine-tuning from the three LUNA25-trained models (Table S9a). It also added last-block and full fine-tuning from the LIDC model with a quarter of the epochs, 15√(2120/*n*), for 100 to 400 patients (Table S9b). Finally, it added a two-level bootstrap that resampled repeats and then patients (Table S10). Amendment A7 (commit ba132dc) gave scratch the same quarter-length schedule at 100 to 400 patients, so that the schedule comparison was symmetric (Table S9c).

Amendment A6 (commit 5f0dfe9) added the released baseline of the LUNA25 challenge (Peeters et al., 2026), an I3D network (Carreira and Zisserman, 2017) with 12 million parameters trained on LUNA25 outcomes. Its official input is a 64-mm cube at 1-mm spacing. We took the central 50 mm of our 64-mm patch and resampled it to 64^3^ voxels. On 600 LUNA25 nodules, scores from this input and from the official input correlated at r = 0.978. The model was used unchanged and fully fine-tuned with Adam (learning rate 10^−4^, weight decay 5 × 10^−4^), binary cross-entropy, batch size 32, mixed precision, random flips and 90° rotations, and 10√(2120/*n*) epochs (Table S12).

## References

Carreira J, Zisserman A. Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset. In: 2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2017. p. 4724-4733. https://doi.org/10.1109/CVPR.2017.502

Fedorov A, Longabaugh WJR, Pot D, Clunie DA, Pieper SD, Gibbs DL, et al. National Cancer Institute Imaging Data Commons: Toward Transparency, Reproducibility, and Scalability in Imaging Artificial Intelligence. Radiographics. 2023;43:e230180. https://doi.org/10.1148/rg.230180

Krishnaswamy D, Clunie DA, Fedorov A. NLST-Sybil: Expert annotations of tumor regions in the NLST CT images [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.15643334

Krishnaswamy D, Clunie DA, Fedorov A. NLSTSeg: Expert lesion segmentations and radiomics features for NLST CT images [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.17362624

Mikhael PG, Wohlwend J, Yala A, Karstens L, Xiang J, Takigami AK, et al. Sybil: A Validated Deep Learning Model to Predict Future Lung Cancer Risk From a Single Low-Dose Chest Computed Tomography. J Clin Oncol. 2023;41:2191-2200. https://doi.org/10.1200/JCO.22.01345

National Lung Screening Trial Research Team. National Lung Screening Trial (NLST) [dataset]. The Cancer Imaging Archive; 2013. https://doi.org/10.7937/TCIA.HMQ8-J677

Pai S, Bontempi D, Hadzic I, Prudente V, Sokač M, Chaunzwa TL, et al. Foundation model for cancer imaging biomarkers. Nat Mach Intell. 2024;6:354-367. https://doi.org/10.1038/s42256-024-00807-9

Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Annotation Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14673658

Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Imaging Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14223624

Peeters D, Obreja B, Antonissen N, Saghir Z, Pastorino U, Silva M, et al. Benchmarking of AI and Radiologists for Indeterminate Lung Nodule Malignancy Risk Estimation at Screening CT: The LUNA25 Challenge. Radiol Artif Intell. 2026;8:e260179. https://doi.org/10.1148/ryai.260179

Renoust B, Baudot P, Voyton CM, Chikbouni D, Foriel T, Haddou Y, et al. LIDC-IDRI-like Multi-Reader annotations of lung nodules on NLST CT scans (LIDC-annot-NLST501) [dataset]. The Cancer Imaging Archive; 2026. https://doi.org/10.7937/Y2DX-E334

Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiol Artif Intell. 2024;6:e240300. https://doi.org/10.1148/ryai.240300
