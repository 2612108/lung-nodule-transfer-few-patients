# Fine-tuning a rating-pretrained lung nodule model with few outcome-labeled patients: comparison with training from scratch and with the unchanged model

Quang-Tuyen Lai^1^ (ORCID 0009-0003-9898-9696), Thanh-Nghia Nguyen^1,*^ (ORCID 0000-0001-7366-2257)

^1^ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

^*^ Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn

**Acknowledgments** The authors thank the teams that built and shared the LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and Duke Lung Cancer Screening datasets.

## Abstract

**Purpose** A screening site that builds its own nodule malignancy model often has only a few hundred patients with confirmed outcomes. We asked whether fine-tuning a model pretrained on public radiologist ratings helps, compared both with training from scratch and with using the pretrained model unchanged.

**Methods** A three-dimensional convolutional network pretrained on LIDC-IDRI radiologist ratings was adapted to random patient subsets of LUNA25 (106 to 2120 patients; ten subsets per size). Head retraining, last-block fine-tuning, and full fine-tuning were compared with training from scratch and with the unchanged (zero-shot) model. The primary test set was 648 National Lung Screening Trial (NLST) patients not in LUNA25. The external set was the Duke Lung Cancer Screening dataset (1613 patients).

**Results** With 106 patients, full fine-tuning reached a mean single-run area under the curve (AUC) of 0.867 on held-out NLST, against 0.793 from scratch (difference +0.074; 95% CI, 0.046 to 0.100) and 0.863 for the zero-shot model (+0.004; 95% CI, −0.019 to 0.025). Fine-tuning exceeded the zero-shot model on held-out NLST with 530 or more patients (+0.043 to +0.061). No such gain was seen on NLST nodules marked by one reader group, in 10–20-mm nodules, or on the external set (−0.011 to +0.019).

**Conclusion** With about 100 outcome-labeled patients, fine-tuning beat training from scratch but not the unchanged pretrained model. Gains with more patients were confined to the test set that shared the source of the training labels.

**Keywords** Lung neoplasms · Pulmonary nodule · Transfer learning · Deep learning · Computed tomography · Sample size

## Introduction

Low-dose computed tomography (CT) screening reduces lung cancer mortality [1, 2], but most screen-detected nodules are benign. Deciding which nodules need work-up remains difficult [3]. Deep learning models estimate nodule malignancy with high discrimination when they are trained on thousands of screening examinations [4–6]. Most hospitals and screening programs cannot assemble such data. Labels need pathology or long follow-up, and expert annotation is costly [7, 8]. A new site may have only a few hundred patients with confirmed outcomes.

When labels are scarce, one remedy is more training data, by synthesis [9, 10] or by semi-supervised and self-supervised learning [11, 12]. Another is transfer learning, which adapts a model trained on another dataset [13, 14]. For medical images, its value depends on the target size, the similarity of source and target tasks, and how much of the network is retrained [15–18]. Retraining only the output layer keeps the source features. Full fine-tuning can adapt them but may also distort them [19]. For three-dimensional CT, Models Genesis and the FMCIB foundation model have been proposed as starting points [20, 21].

For lung nodules, the evidence is incomplete. Obreja et al. measured how performance grows with the size of the training set, but without transfer [22]. Tushar et al. compared several pretrained starting points across screening datasets at a single training size [23]. Other studies transferred models between populations or compared adaptation methods, again at one training size [24, 25]. Most such studies compare fine-tuning with training from scratch. A site, however, has a third option: to use a pretrained model as it is, with no local training. If that model already performs well, the useful question is whether local fine-tuning improves on it, not whether it improves on a weak model trained from scratch. In addition, the largest public nodule dataset with expert labels, LIDC-IDRI, carries radiologist ratings of suspected malignancy rather than confirmed diagnoses [26]. How a model trained on such ratings compares with outcome-trained models has not been measured across target sizes.

We therefore asked three questions. First, with how many outcome-labeled patients does fine-tuning a rating-pretrained model beat training from scratch? Second, with how many does it beat the unchanged model? Third, which part of the network should be retrained? We answered them with a learning-curve study on public screening data that followed a written protocol, with a held-out test set and an external test set.

## Materials and methods

### Study design and protocol history

The study followed a written protocol that fixed the data, training settings, arms, and analyses before any training run (repository commit 98aa337). Two amendments followed, both recorded before the runs they affect. Amendment A1 (commit 8da03e2) set the initialization of the new output layer after smoke tests (see Model adaptation). Amendment A2 (commit f384751) followed an analysis and review of the first three runs per size. That analysis averaged the scores of models trained on three different subsets, which no single site could build. A2 therefore made the AUC of a single training run the primary estimand and added seven new subsets per size (ten in total). It also made the zero-shot model a co-primary comparator and added two sensitivity analyses. Because A2 followed the first results, its estimand and the zero-shot comparison should be read as post hoc; the first analysis is reported alongside. Further post hoc analyses were added after review. Fig. 1 summarizes the design. No test data were used for training or model selection.

### Data

*Source data.* In LIDC-IDRI, up to four radiologists marked nodules of 3 mm or larger on thoracic CT and rated their likelihood of malignancy from 1 to 5 [26]. Nodules were grouped by the mean rating into benign (below 2.5), indeterminate (2.5 to below 3.5), and malignant (3.5 or higher). The source model used 733 patients with 2259 nodules. Patients with a pathology diagnosis record were kept out of source training, so that they remain available for a separate analysis against pathology.

*Target data.* LUNA25 is a public development set of nodules from NLST participants [27, 28]. It contains 2120 patients with 6163 annotated nodules, of which 555 are labeled malignant from the NLST cancer outcome. LUNA25 served only as the target training pool.

*Held-out NLST test set (primary).* CT series and three independent expert annotation collections were obtained from the National Cancer Institute Imaging Data Commons [29, 30]. These were NLST-Sybil bounding boxes of screen-detected cancers [6, 31], NLSTSeg lesion segmentations [32], and LIDC-annot-NLST501, in which four radiologists per scan marked nodules with the LIDC protocol [33]. A lesion was malignant if NLST-Sybil or NLSTSeg annotated it as cancer, on every examination and series on which it was annotated. A LIDC-protocol nodule was also malignant if it lay within 10 mm of such a lesion in the same series. It was benign if it was a LIDC-protocol nodule in a participant without a lung cancer diagnosis during the trial. Duplicate cancer annotations were merged within a series, but not across series or examinations. Other lesions were excluded, and all LUNA25 participants were removed. The test set had 648 patients with 2617 nodules, 745 of them malignant; 347 patients had cancer. One cancer can thus contribute several malignant nodules, so we also report a patient-level analysis. These patients come from the same trial as LUNA25, so we call the set held-out rather than external.

*LIDC-protocol subset.* Most malignant lesions in the held-out set came from the cancer annotation projects, whereas all benign lesions were LIDC-protocol nodules. Malignant lesions from the cancer projects were also larger (median diameter 32 mm for NLST-Sybil and 14 mm for NLSTSeg, against 5 mm for benign nodules). A model could therefore exploit differences between annotation projects, for example in lesion size or in how lesion centers were placed. A prespecified sensitivity analysis used only LIDC-annot-NLST501 nodules (1938 nodules in 356 patients, 66 malignant), where benign and malignant nodules were marked by the same readers.

*External test set.* The Duke Lung Cancer Screening (DLCS) dataset contains annotated nodules on one screening CT per patient from a different institution, period, and scanner fleet [34, 35]. It had 1613 patients, 144 with lung cancer. DLCS gives the cancer label per patient, so the patient score was the maximum nodule score.

### Preprocessing

The same preprocessing was applied to all datasets. Each nodule was cut from the CT volume around its annotated center, resampled to 1-mm isotropic voxels, and padded or cropped to 64 × 64 × 64 mm. Intensities were windowed from −1000 to 400 HU and scaled to [0, 1]. The network received the central 32-mm cube. Training used random flips, 90° rotations, shifts of up to 4 voxels, and small intensity changes.

### Network and source training

The network was a compact three-dimensional residual CNN [36] with 0.21 million parameters; compact networks have also been proposed for other medical image tasks [37]. It had a 16-channel input convolution and two residual blocks with 32 and 64 channels, each followed by max pooling. Global average pooling, a 32-unit fully connected layer with dropout of 0.4, and a three-class output for the LIDC groups followed. Three source models were trained on LIDC-IDRI for 60 epochs with AdamW [38]. Settings were a learning rate of 10^−3^, weight decay of 10^−3^, batch size 32, a cosine schedule with 5 warm-up epochs, and class-weighted cross-entropy. The checkpoint with the best macro F1 score on a LIDC validation split of 110 patients was kept. The source models never saw LUNA25, NLST, or DLCS images.

### Model adaptation

For the binary target task, a linear layer mapped the three source outputs to two classes (benign, malignant). Four arms were trained on each target subset:

- *Scratch*: random initialization; all layers trained with a learning rate of 10^−3^.
- *Head retraining*: LIDC weights; convolutional layers frozen, including batch-normalization statistics; fully connected layers trained (10^−3^).
- *Last-block fine-tuning*: LIDC weights; the second residual block (10^−4^) and the fully connected layers (10^−3^) trained.
- *Full fine-tuning*: LIDC weights; all layers trained (10^−4^ for convolutional layers, 10^−3^ for fully connected layers).

All arms used the same optimizer, augmentation, batch size, and class-weighted loss as the source training. Small subsets contain too few cancers for a stable validation split, so no checkpoint was selected. Each run trained for a fixed number of epochs, E = round(60/√f) for target fraction f, and the last epoch was used. This gave 268, 190, 120, 85, and 60 epochs for 5%, 10%, 25%, 50%, and 100%.

Under Amendment A1, the binary layer of the transfer arms started at the zero-shot decision of the source model. This decision was the malignant output minus the mean of the benign and indeterminate outputs. The scratch arm kept a random layer. A1 was prompted by a smoke test on a 5% subset, in which a randomly initialized layer gave an inverted solution. That smoke test was scored on held-out NLST (AUC 0.36). To check whether A1 depended on this use of test data, A2 added three sensitivity arms. They repeated the transfer arms with a random binary layer and flipped the score sign only if the AUC on the run's own training patients was below 0.5. These arms were run at 5% and 10%.

### Target subsets

Target fractions were 5%, 10%, 25%, 50%, and 100% of the 2120 LUNA25 patients (106, 212, 530, 1060, and 2120 patients). For each subset index k = 0 to 9, patients were randomly ordered once, and each subset contained the first patients of that order. Smaller subsets were therefore nested within larger ones. All nodules of the selected patients were used. Run k used subset k, random seed k, and source model k mod 3. At 100%, all subsets are identical and k varies only the initialization. The 5% subsets contained 12 to 42 cancers (Table 1).

### Reference models

The *zero-shot LIDC model* applied source model k mod 3 without any target training; its score was the softmax probability of the malignant class. The *size-only model* was a logistic regression on the log of the automatic nodule diameter. The diameter was measured in the same way in every dataset (largest sphere inside the −400 HU mask within 5 mm of the nodule center). Because the AUC of a monotone function of size does not depend on the fitted slope, this model has the same AUC at every training size. The *FMCIB probe* was a logistic regression (regularization C = 3 × 10^−4^, class-balanced) on frozen features of the FMCIB foundation model [21]. C was fixed in the protocol, not tuned, and the probe was fitted on the same subsets.

### Statistical analysis

The primary endpoint was the nodule-level area under the receiver operating characteristic curve (AUC) on held-out NLST. For each arm and size, we report the mean AUC of the ten single runs. Its 95% confidence interval (CI) came from a two-level bootstrap with 2000 replicates [39]. Each replicate resampled the ten runs and then the test patients, keeping all nodules of a patient together. Differences were paired by subset index k and patient resample, and reported as means of run-level differences. The primary comparisons were each transfer arm against scratch (protocol v1) and against the zero-shot model (added in A2) at the same size. Under A2, "transfer is worthwhile" required a gain over both. The protocol equivalence criterion asked whether the lower 95% bound of an arm's AUC exceeded the AUC of scratch with all data minus 0.02. This margin was a protocol choice, and the criterion ignores the uncertainty of the scratch estimate. CIs of differences that contained 0 were not taken as evidence of equivalence. DLCS AUCs were computed at the patient level. The LIDC-protocol subset and the sensitivity arms were prespecified sensitivity analyses. All DLCS comparisons and comparisons with the FMCIB probe and size were exploratory. No correction for multiplicity was applied. Post hoc analyses after review were patient-level AUC on held-out NLST (maximum nodule score) and nodule-level AUC within diameter strata (<10, 10–20, and ≥20 mm). We also compared the original and added subsets (1000 bootstrap replicates; 300 for strata). Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable [40].

### Software and use of AI tools

Analyses used Python 3.12, PyTorch 2.11, and scikit-learn 1.9 on one NVIDIA GeForce RTX 3060 graphics card (12 GB). Training took 19 to 268 s per run. Claude (Anthropic), a large language model, was used to help write analysis code and to draft and edit the manuscript. The authors checked all code, numbers, and text and take full responsibility for them.

## Results

### Data

The target subsets and test sets are summarized in Table 1. All 200 planned main runs and 60 sensitivity runs were completed. The three original and seven added subsets gave similar results (for full fine-tuning with 106 patients, mean AUC 0.869 and 0.866). Table 2 gives the AUCs of all arms, and Fig. 2 shows the learning curves.

### Held-out NLST: transfer against scratch

With 106 patients, scratch reached a mean single-run AUC of 0.793 (95% CI, 0.759–0.826). Last-block and full fine-tuning reached 0.871 and 0.867, with paired differences of +0.078 (95% CI, 0.050 to 0.107) and +0.074 (95% CI, 0.046 to 0.100) (Fig. 3a). With 212 patients, the gains were +0.034 for last-block and +0.036 for full fine-tuning. From 530 patients onward, last-block and full fine-tuning were within 0.01 of scratch (−0.007 to +0.009), and head retraining was worse than scratch (−0.027 with all patients).

Last-block and full fine-tuning also reduced run-to-run variation (Fig. 4). With 106 patients, single-run AUCs ranged from 0.71 to 0.85 from scratch (SD 0.045) and from 0.82 to 0.89 after full fine-tuning (SD 0.024). Head retraining was not more stable than scratch at this size (0.69 to 0.90; SD 0.059).

### Held-out NLST: transfer against the unchanged model

The zero-shot LIDC model reached 0.863 (95% CI, 0.838–0.887) with no target training. With 106 patients, no fine-tuned arm was better than it (Fig. 3b): the differences were +0.008 (95% CI, −0.014 to 0.029) for last-block and +0.004 (95% CI, −0.019 to 0.025) for full fine-tuning. With 212 patients, full fine-tuning was marginally better (+0.020 (95% CI, 0.001 to 0.040)), and last-block fine-tuning was not (+0.018 (95% CI, −0.001 to 0.037)). From 530 patients onward, last-block and full fine-tuning were better than the zero-shot model (+0.043 to +0.061). Scratch also exceeded it from 530 patients (+0.039). Thus, under the A2 rule, transfer was worthwhile on held-out NLST from 530 patients for both fine-tuning arms. The result for full fine-tuning with 212 patients was borderline. In the first analysis, scores were averaged over three subsets. There, full fine-tuning with 106 patients reached 0.904. It exceeded the zero-shot model on held-out NLST (+0.036 (95% CI, 0.017 to 0.055)) but not on DLCS (−0.009 (95% CI, −0.035 to 0.015)).

### Equivalence criterion

The equivalence threshold was 0.907 (scratch with all data minus 0.02). No arm met it with fewer than 2120 patients, and full fine-tuning did not meet it even with all patients (lower bound 0.906). The data therefore do not support a claim about the number of patients saved by transfer.

### Sensitivity analyses

On the LIDC-protocol subset, the zero-shot model reached 0.952 (95% CI, 0.909–0.983) (Table 2; Fig. 2b). No fine-tuned arm was better than it at any size (−0.034 to +0.010). With 106 patients, full fine-tuning was worse (−0.034 (95% CI, −0.059 to −0.008)), and scratch was worse still (−0.098).

With a random binary layer (Online Resource 1, Table S1; Fig. 4), full fine-tuning was still better than scratch with 106 patients (+0.056 (95% CI, 0.026 to 0.086)). Head retraining and last-block fine-tuning, however, gave four of 20 runs with an AUC below 0.75 at this size, including two near-inverted runs (AUC 0.40 and 0.41). The sign check on training data caught one run, at 212 patients. Thus, A1 mattered for the partly frozen arms, and inverted solutions could not be detected reliably from training data.

### Post hoc analyses on held-out NLST

At the patient level (Online Resource 1, Table S2), the zero-shot model reached 0.845 (95% CI, 0.813–0.877). Full fine-tuning with 106 patients reached 0.816 (−0.029 (95% CI, −0.060 to 0.002)). Fine-tuning exceeded the zero-shot model only with 530 or more patients (+0.024 to +0.033 for full fine-tuning).

Within diameter strata (Table S2), the pattern depended on size. Below 10 mm (1873 nodules, 86 malignant), models trained with 530 or more patients beat the zero-shot model (+0.081 (95% CI, 0.044 to 0.125) for full fine-tuning with all patients). Between 10 and 20 mm (276 nodules, 198 malignant), the zero-shot model reached 0.850 (95% CI, 0.801–0.899). It beat every target-trained model at 106 to 530 patients, and no model exceeded it (−0.047 (95% CI, −0.096 to 0.000) for full fine-tuning with all patients). Nodules of 20 mm or more were almost all malignant (461 of 468), so their AUC is not informative.

### External DLCS (exploratory)

On DLCS, all models reached lower AUCs than on held-out NLST (Fig. 2c). The zero-shot model reached 0.762 (95% CI, 0.715–0.807). Scratch with 106 patients was worse than it (−0.044 (95% CI, −0.077 to −0.009)). No fine-tuned arm was better than the zero-shot model at any size (−0.011 to +0.019; Fig. 3c), although the CIs do not exclude gains of about 0.02 to 0.04. Scratch with all patients reached 0.788 (95% CI, 0.741–0.831) (+0.025 (95% CI, 0.000 to 0.054)). The FMCIB probe reached 0.745 to 0.785, and size alone 0.719.

On held-out NLST, the FMCIB probe reached 0.827 to 0.863, below fine-tuning at every size, and size alone 0.719.

## Discussion

With few outcome-labeled patients, fine-tuning a CNN pretrained on public radiologist ratings helped only relative to training from scratch. It did not improve on the pretrained model used as it was. Gains over that model appeared only on the full held-out NLST set and only from about 530 patients.

Against scratch, our results agree with prior work: pretraining helps most when target data are scarce [13, 15, 17, 22]. However, scratch with 106 patients was a weak model, so a large gain over it says little. The unchanged pretrained model needed no local labels and was not worse.

The test sets disagreed on the value of target training. On the full held-out NLST set, models trained on LUNA25 outcomes, including scratch, beat the zero-shot model by up to 0.06 AUC. On the LIDC-protocol subset and on DLCS, the gain was near zero. LUNA25 labels and the held-out malignant lesions both come from NLST cancer annotations, while the benign lesions come from the LIDC-protocol project. Part of the gain on the full held-out set may therefore reflect cues shared by the cancer annotation projects rather than better malignancy features. The strata support this reading. Target training helped in nodules below 10 mm, where benign LIDC-protocol nodules meet small project-annotated cancers. It did not help in 10–20-mm nodules, where malignancy is hardest to judge. The LIDC-protocol subset removes the source cue but may favor the source model, whose labels came from the same protocol. DLCS shares neither. There, no fine-tuned model was better than the unchanged model, although our data cannot exclude small gains. Such shifts between datasets are a known source of overestimated performance [41, 42].

The choice of what to retrain mattered. Head retraining was unstable with 106 patients and fell behind scratch once 530 or more patients were available. Features learned from radiologist ratings are therefore useful but not sufficient when many outcome labels exist. Last-block and full fine-tuning gave similar results, in line with transfer benchmarks [16, 18]. The new output layer also needed care: with a random initialization, partly frozen models sometimes converged to near-inverted solutions that a sign check on training data did not reveal. Initializing the layer at the source decision avoided this failure.

Our first analysis shows a reporting pitfall. Averaging the scores of models trained on different subsets raised the AUC with 106 patients from 0.867 to 0.904. Such an ensemble uses more than 106 patients, so learning-curve studies should report single runs over many subsets.

For practice, these results suggest that a site should first evaluate an available pretrained model on its own data. Fine-tuning at least the last block may then be tried with a few hundred outcome-labeled patients. Any gain should be confirmed on data that do not share annotation sources with the training data. We did not fine-tune on data from a new institution, so this advice needs confirmation there.

This study has limitations. First, the held-out NLST set shares its trial with LUNA25, has the annotation-source imbalance described above, and contains repeated annotations of one cancer. Our extra analyses address this only partly; lesions were not re-centered with one common method. Second, the LIDC-protocol subset had only 66 malignant nodules, and DLCS only 144 patients with cancer, so differences of about 0.02 cannot be excluded. Third, all arms used one fixed training rule, and scratch was not tuned. Fourth, we tested one source dataset and one small network and did not fine-tune on data from a new institution. Established public models or fine-tuned foundation models [20, 21] may behave differently. Fifth, A1 was prompted by a smoke test scored on test data, and A2 followed the first results. Sixth, there was no correction for multiplicity. Seventh, calibration and decision thresholds were not studied.

## Conclusion

With about 100 outcome-labeled patients, fine-tuning a model pretrained on LIDC-IDRI ratings beat training from scratch. It did not beat the unchanged pretrained model. Fine-tuning added discrimination on held-out NLST from about 530 patients, but not on nodules marked by one reader group, in 10–20-mm nodules, or on an external dataset. A pretrained model should be evaluated as it is before it is fine-tuned.

<!--REFERENCES-->
1. The National Lung Screening Trial Research Team. Reduced Lung-Cancer Mortality with Low-Dose Computed Tomographic Screening. N Engl J Med. 2011;365:395-409. https://doi.org/10.1056/NEJMoa1102873
2. de Koning HJ, van der Aalst CM, de Jong PA, Scholten ET, Nackaerts K, Heuvelmans MA, et al. Reduced Lung-Cancer Mortality with Volume CT Screening in a Randomized Trial. N Engl J Med. 2020;382:503-513. https://doi.org/10.1056/NEJMoa1911793
3. MacMahon H, Naidich DP, Goo JM, Lee KS, Leung ANC, Mayo JR, et al. Guidelines for Management of Incidental Pulmonary Nodules Detected on CT Images: From the Fleischner Society 2017. Radiology. 2017;284:228-243. https://doi.org/10.1148/radiol.2017161659
4. Ardila D, Kiraly AP, Bharadwaj S, Choi B, Reicher JJ, Peng L, et al. End-to-end lung cancer screening with three-dimensional deep learning on low-dose chest computed tomography. Nat Med. 2019;25:954-961. https://doi.org/10.1038/s41591-019-0447-x
5. Venkadesh KV, Setio AAA, Schreuder A, Scholten ET, Chung K, Wille MMW, et al. Deep Learning for Malignancy Risk Estimation of Pulmonary Nodules Detected at Low-Dose Screening CT. Radiology. 2021;300:438-447. https://doi.org/10.1148/radiol.2021204433
6. Mikhael PG, Wohlwend J, Yala A, Karstens L, Xiang J, Takigami AK, et al. Sybil: A Validated Deep Learning Model to Predict Future Lung Cancer Risk From a Single Low-Dose Chest Computed Tomography. JCO. 2023;41:2191-2200. https://doi.org/10.1200/JCO.22.01345
7. Willemink MJ, Koszek WA, Hardell C, Wu J, Fleischmann D, Harvey H, et al. Preparing Medical Imaging Data for Machine Learning. Radiology. 2020;295:4-15. https://doi.org/10.1148/radiol.2020192224
8. Tan S, Zhang T, Deng Y, Nie Z, Wu X, Yan X, et al. A study for expert-informed active pulmonary nodule segmentation. Biomed Eng Lett. 2025;15:735-748. https://doi.org/10.1007/s13534-025-00474-8
9. Mert A. Enhanced dataset synthesis using conditional generative adversarial networks. Biomed Eng Lett. 2023;13:41-48. https://doi.org/10.1007/s13534-022-00251-x
10. Chen H, Liu Y, Liu C, Wang Q, Wang R. Lung nodule synthesis guided by customized multi-confidence masks. Biomed Eng Lett. 2025;15:917-927. https://doi.org/10.1007/s13534-025-00490-8
11. Xiao Z, Sun H, Liu F. Semi-supervised CT image segmentation via contrastive learning based on entropy constraints. Biomed Eng Lett. 2024;14:1023-1035. https://doi.org/10.1007/s13534-024-00387-y
12. Choi K. Self-supervised learning for CT image denoising and reconstruction: a review. Biomed Eng Lett. 2024;14:1207-1220. https://doi.org/10.1007/s13534-024-00424-w
13. Tajbakhsh N, Shin JY, Gurudu SR, Hurst RT, Kendall CB, Gotway MB, et al. Convolutional Neural Networks for Medical Image Analysis: Full Training or Fine Tuning? IEEE Trans Med Imaging. 2016;35:1299-1312. https://doi.org/10.1109/TMI.2016.2535302
14. Liu J, Jiao G. Cross-domain additive learning of new knowledge rather than replacement. Biomed Eng Lett. 2024;14:1137-1146. https://doi.org/10.1007/s13534-024-00399-8
15. Raghu M, Zhang C, Kleinberg J, Bengio S. Transfusion: understanding transfer learning for medical imaging. In: Advances in Neural Information Processing Systems 32 (NeurIPS 2019). 2019. p. 3347-57. https://doi.org/10.48550/arXiv.1902.07208
16. Kornblith S, Shlens J, Le QV. Do Better ImageNet Models Transfer Better? In: 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2019. p. 2656-2666. https://doi.org/10.1109/CVPR.2019.00277
17. He K, Girshick R, Dollar P. Rethinking ImageNet Pre-Training. In: 2019 IEEE/CVF International Conference on Computer Vision (ICCV). 2019. p. 4917-4926. https://doi.org/10.1109/ICCV.2019.00502
18. Hosseinzadeh Taher MR, Haghighi F, Gotway MB, Liang J. Large-scale benchmarking and boosting transfer learning for medical image analysis. Med Image Anal. 2025;102:103487. https://doi.org/10.1016/j.media.2025.103487
19. Kumar A, Raghunathan A, Jones R, Ma T, Liang P. Fine-tuning can distort pretrained features and underperform out-of-distribution. In: International Conference on Learning Representations (ICLR 2022). 2022. https://doi.org/10.48550/arXiv.2202.10054
20. Zhou Z, Sodha V, Pang J, Gotway MB, Liang J. Models Genesis. Med Image Anal. 2021;67:101840. https://doi.org/10.1016/j.media.2020.101840
21. Pai S, Bontempi D, Hadzic I, Prudente V, Sokač M, Chaunzwa TL, et al. Foundation model for cancer imaging biomarkers. Nat Mach Intell. 2024;6:354-367. https://doi.org/10.1038/s42256-024-00807-9
22. Obreja B, Bosma J, Venkadesh KV, Saghir Z, Prokop M, Jacobs C. Characterizing the Impact of Training Data on Generalizability: Application in Deep Learning to Estimate Lung Nodule Malignancy Risk. Radiol Artif Intell. 2025;7:e240636. https://doi.org/10.1148/ryai.240636
23. Tushar FI, Wang A, Dahal L, Samei E, Harowicz MR, Kalpathy-Cramer J, et al. Reproducible Benchmarking for Lung Nodule Detection and Malignancy Classification Across Multiple Low-Dose CT Datasets. arXiv [preprint]. 2024. https://doi.org/10.48550/arXiv.2405.04605
24. Chen JR, Hou KY, Wang YC, Lin SP, Mo YH, Peng SC, et al. Enhanced Malignancy Prediction of Small Lung Nodules in Different Populations Using Transfer Learning on Low-Dose Computed Tomography. Diagnostics. 2025;15:1460. https://doi.org/10.3390/diagnostics15121460
25. Veasey BP, Amini AA. Low-Rank Adaptation of Pre-Trained Large Vision Models for Improved Lung Nodule Malignancy Classification. IEEE Open J Eng Med Biol. 2025;6:296-304. https://doi.org/10.1109/ojemb.2025.3530841
26. Armato SG, McLennan G, Bidaut L, McNitt‐Gray MF, Meyer CR, Reeves AP, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A Completed Reference Database of Lung Nodules on CT Scans. Med Phys. 2011;38:915-931. https://doi.org/10.1118/1.3528204
27. Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Imaging Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14223624
28. Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Annotation Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14673658
29. Fedorov A, Longabaugh WJR, Pot D, Clunie DA, Pieper SD, Gibbs DL, et al. National Cancer Institute Imaging Data Commons: Toward Transparency, Reproducibility, and Scalability in Imaging Artificial Intelligence. Radiographics. 2023;43:e230180. https://doi.org/10.1148/rg.230180
30. National Lung Screening Trial Research Team. National Lung Screening Trial (NLST) [dataset]. The Cancer Imaging Archive; 2013. https://doi.org/10.7937/TCIA.HMQ8-J677
31. Krishnaswamy D, Clunie DA, Fedorov A. NLST-Sybil: Expert annotations of tumor regions in the NLST CT images [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.15643334
32. Krishnaswamy D, Clunie DA, Fedorov A. NLSTSeg: Expert lesion segmentations and radiomics features for NLST CT images [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.17362624
33. Renoust B, Baudot P, Voyton CM, Chikbouni D, Foriel T, Haddou Y, et al. LIDC-IDRI-like Multi-Reader annotations of lung nodules on NLST CT scans (LIDC-annot-NLST501) [dataset]. The Cancer Imaging Archive; 2026. https://doi.org/10.7937/Y2DX-E334
34. Wang AJ, Tushar FI, Harowicz MR, Tong BC, Lafata KJ, Tailor TD, et al. The Duke Lung Cancer Screening (DLCS) Dataset: A Reference Dataset of Annotated Low-Dose Screening Thoracic CT. Radiol Artif Intell. 2025;7:e240248. https://doi.org/10.1148/ryai.240248
35. Wang A, Tushar FI, Harowicz MR, Lafata KJ, Tailor TD, Lo JY. Duke Lung Cancer Screening Dataset 2024 [dataset]. Zenodo; 2024. https://doi.org/10.5281/zenodo.13799069
36. He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. In: 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016. p. 770-778. https://doi.org/10.1109/CVPR.2016.90
37. D’Souza G, Siddalingaswamy PC, Pandya MA. AlterNet-K: a small and compact model for the detection of glaucoma. Biomed Eng Lett. 2024;14:23-33. https://doi.org/10.1007/s13534-023-00307-6
38. Loshchilov I, Hutter F. Decoupled weight decay regularization. In: International Conference on Learning Representations (ICLR 2019). 2019. https://doi.org/10.48550/arXiv.1711.05101
39. Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman and Hall/CRC; 1994. https://doi.org/10.1201/9780429246593
40. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiol Artif Intell. 2024;6:e240300. https://doi.org/10.1148/ryai.240300
41. Varoquaux G, Cheplygina V. Machine learning for medical imaging: methodological failures and recommendations for the future. NPJ Digit Med. 2022;5:48. https://doi.org/10.1038/s41746-022-00592-y
42. Geirhos R, Jacobsen JH, Michaelis C, Zemel R, Brendel W, Bethge M, et al. Shortcut learning in deep neural networks. Nat Mach Intell. 2020;2:665-673. https://doi.org/10.1038/s42256-020-00257-z
<!--ENDREFS-->

## Statements and Declarations

**Funding** The authors declare that no funds, grants, or other support were received during the preparation of this manuscript.

**Competing interests** The authors have no relevant financial or non-financial interests to disclose.

**Author contributions** Quang-Tuyen Lai: study conception and design, software, data analysis, and first draft of the manuscript. Thanh-Nghia Nguyen: study design, supervision, and critical revision of the manuscript. Both authors read and approved the final manuscript.

**Ethics approval** This study used only publicly available, de-identified data. Ethics approval was not required.

**Consent to participate** Not applicable (public, de-identified data).

**Consent to publish** Not applicable. No images of individual patients are shown.

**Data availability** LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and DLCS are publicly available from the cited repositories. The list of held-out NLST lesions is available in the code repository.

**Code availability** The protocol with its amendments, the training and analysis code, the subset definitions, and the trained weights are available at https://github.com/2612108/lung-nodule-transfer-few-patients.

<!--TABLES-->

**Table 1** Target subsets of LUNA25 and test sets

| Set | Patients | Nodules | Malignant | Epochs |
|---|---|---|---|---|
| LUNA25 5% | 106 | 281–372 | 12–42 | 268 |
| LUNA25 10% | 212 | 574–720 | 36–75 | 190 |
| LUNA25 25% | 530 | 1503–1649 | 127–159 | 120 |
| LUNA25 50% | 1060 | 3015–3201 | 264–312 | 85 |
| LUNA25 100% | 2120 | 6163 | 555 | 60 |
| Held-out NLST | 648 | 2617 | 745 | – |
| LIDC-protocol subset | 356 | 1938 | 66 | – |
| DLCS | 1613 | – | 144 patients | – |

Ranges are over the ten subsets. Malignant counts refer to nodules, except for DLCS (patients with cancer). DLCS, Duke Lung Cancer Screening; NLST, National Lung Screening Trial

**Table 2** Mean single-run AUC by arm and number of target patients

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
|  | 2120 | 0.863 (0.839–0.886)^a^ | 0.000 | 0.932 (0.888–0.966)^a^ | 0.785 (0.740–0.827) |
| Size only | any | 0.719 (0.686–0.751) | – | 0.823 (0.764–0.872) | 0.719 (0.668–0.767) |

Values are the mean AUC of ten single runs with two-level bootstrap 95% confidence intervals; SD is the standard deviation across runs on held-out NLST. Held-out NLST and the LIDC-protocol subset are at the nodule level; DLCS is at the patient level (maximum nodule score). The zero-shot model is the source model without target training. FMCIB probe values at 212 to 1060 patients are in Fig. 2. Size only has the same AUC at every size. ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers; NLST, National Lung Screening Trial

<!--FIGURES-->

**Fig. 1** Study design. A compact three-dimensional CNN pretrained on LIDC-IDRI radiologist ratings was adapted to ten random patient subsets of LUNA25 at each of five sizes with three transfer strategies. It was compared with training from scratch, with the unchanged (zero-shot) model, and with two other reference models. All models were tested on held-out NLST patients not in LUNA25, on its LIDC-protocol subset, and on the external DLCS dataset

**Fig. 2** Mean single-run area under the curve (AUC) against the number of LUNA25 training patients on (a) held-out NLST, nodule level, (b) the LIDC-protocol subset of held-out NLST, and (c) external DLCS, patient level. The x-axis is logarithmic. Bars are two-level bootstrap 95% confidence intervals. The horizontal line and gray band show the zero-shot LIDC model and its 95% confidence interval. Points are slightly offset horizontally for readability

**Fig. 3** Paired AUC differences with two-level bootstrap 95% confidence intervals. (a) Transfer arms minus scratch on held-out NLST. (b) Fine-tuned arms and scratch minus the zero-shot model on held-out NLST. (c) The same as (b) on external DLCS. The dashed line marks no difference

**Fig. 4** Single-run AUCs on held-out NLST with 106 (a) and 212 (b) LUNA25 training patients. Each marker is one of ten runs; horizontal bars mark the mean. Arms marked "random" used a randomly initialized output layer. The dashed line marks the zero-shot LIDC model
