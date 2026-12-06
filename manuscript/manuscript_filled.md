# Transfer learning for lung nodule malignancy classification with few target patients: a learning-curve study with held-out and external testing

Quang-Tuyen Lai^1^ (ORCID 0009-0003-9898-9696), Thanh-Nghia Nguyen^1,*^ (ORCID 0000-0001-7366-2257)

^1^ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

^*^ Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn

**Acknowledgments** The authors thank the teams that built and shared the LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and Duke Lung Cancer Screening datasets.

## Abstract

**Purpose** A screening site that trains its own nodule malignancy model often has only a few hundred patients with confirmed outcomes. We asked how much pretraining on public radiologist ratings helps, which layers to retrain, and when the benefit disappears.

**Methods** A three-dimensional convolutional neural network (0.21 million parameters) was pretrained on LIDC-IDRI radiologist ratings. It was then adapted to nested patient subsets of LUNA25 (5% to 100%; 106 to 2120 patients; 12 to 555 cancers) by head retraining, last-block fine-tuning, or full fine-tuning, and compared with training from scratch (three seeds; settings fixed in a protocol). The primary test set was 648 National Lung Screening Trial (NLST) patients not in LUNA25 (2617 nodules, 745 malignant). The external test set was the Duke Lung Cancer Screening dataset (1613 patients, 144 with cancer).

**Results** With 106 patients, full fine-tuning reached an area under the curve (AUC) of 0.904 on held-out NLST versus 0.848 from scratch (difference +0.056 (95% CI, 0.035 to 0.076)). Single training runs were more stable after transfer (AUC 0.869 ± 0.020 vs 0.767 ± 0.049). The gain was +0.018 (0.006 to 0.028) with 212 patients and absent from 530 patients onward. Head retraining was worse than scratch from 530 patients onward. On the external set, transfer helped only with 106 patients (+0.037 (0.003 to 0.069)). A foundation-model probe and nodule size were weaker.

**Conclusion** Starting from a public rating-trained model is worthwhile when fewer than about 200 outcome-labeled patients are available; beyond about 500 patients, training from scratch is as good.

**Keywords** Lung neoplasms · Pulmonary nodule · Transfer learning · Deep learning · Computed tomography · Sample size

## Introduction

Low-dose computed tomography (CT) screening reduces lung cancer mortality [1, 2], but most screen-detected nodules are benign, and deciding which nodules need work-up remains difficult [3]. Deep learning models estimate nodule malignancy with high discrimination when they are trained on thousands of screening examinations [4–6]. Most hospitals and screening programs, however, cannot assemble such data. Labels need pathology or long follow-up, and expert annotation is costly [7, 8]. A new site may have only a few hundred patients with confirmed outcomes.

Two remedies are common when labels are scarce. One is to create more training data, for example by synthesis [9, 10] or by semi-supervised and self-supervised learning [11, 12]. The other is transfer learning: start from a model trained on another dataset and adapt it to the target data [13–15]. For medical images, the value of transfer depends on the size of the target set, on how close the source task is to the target task, and on how much of the network is retrained [16–19]. Retraining only the output layer keeps the source features, while full fine-tuning can adapt them but may also distort them [20]. For three-dimensional CT, pretrained models such as Models Genesis, Med3D, and the FMCIB foundation model have been proposed as starting points [21–23].

For lung nodules, the evidence on these questions is incomplete. Obreja et al. measured how performance grows with the size of the training set, but without transfer [24]. Tushar et al. compared several pretrained starting points across screening datasets, but at a single training size [25]. Other studies transferred models between populations or compared adaptation methods, again at one training size [26, 27]. In addition, the largest public nodule dataset with expert labels, LIDC-IDRI, carries radiologist ratings of suspected malignancy rather than confirmed diagnoses [28]. Whether a model trained on such ratings is a useful starting point for outcome-labeled screening data has not been measured across target sizes.

We therefore asked three practical questions. First, how much does starting from a public model pretrained on LIDC-IDRI ratings improve discrimination when a site has few outcome-labeled patients? Second, which part of the network should be retrained? Third, at what number of target patients does the benefit disappear? We answered them with a prespecified learning-curve study on public screening data, with a held-out test set and an external test set.

## Materials and methods

### Study design

The study followed a written protocol that fixed the data, training settings, arms, and analyses before any training run (repository commit 98aa337). One amendment was made after smoke tests and before the main runs (commit 8da03e2; see Model adaptation). The design is summarized in Fig. 1. No test data were used for training, model selection, or any setting.

### Data

*Source data.* LIDC-IDRI contains thoracic CT scans with nodules of 3 mm or larger marked by up to four radiologists, who rated the likelihood of malignancy from 1 to 5 [28]. Nodules were grouped by the mean rating into benign (below 2.5), indeterminate (2.5 to below 3.5), and malignant (3.5 or higher). The source model used 733 patients with 2259 nodules. Patients with a pathology diagnosis record were kept out of source training.

*Target data.* LUNA25 is a public development set of nodules from NLST participants [29, 30]. It contains 2120 patients with 6163 annotated nodules, of which 555 are labeled malignant from the NLST cancer outcome. LUNA25 served only as the target training pool.

*Held-out NLST test set (primary).* CT series and three independent expert annotation collections were obtained from the National Cancer Institute Imaging Data Commons [31, 32]: NLST-Sybil bounding boxes of screen-detected cancers [6, 33], NLSTSeg lesion segmentations [34], and LIDC-annot-NLST501, in which four radiologists per scan marked nodules with the LIDC protocol [35]. A lesion was malignant if it matched a cancer annotated in NLST-Sybil or NLSTSeg on the examination of the diagnosis year. It was benign if it was a LIDC-protocol nodule in a participant without a lung cancer diagnosis during the trial. Lesions without a clear reference standard and cancer locations on earlier examinations were excluded. All participants in LUNA25 were removed. The test set had 648 patients with 2617 nodules, 745 of them malignant. Because these patients come from the same trial as LUNA25, we call this set held-out rather than external.

*External test set (secondary).* The Duke Lung Cancer Screening (DLCS) dataset contains annotated nodules on one screening CT per patient from a different institution, period, and scanner fleet [36, 37]. It had 1613 patients, 144 labeled as having lung cancer. Because DLCS gives the cancer label per patient, the patient score was the maximum nodule score.

### Preprocessing

The same preprocessing was applied to all datasets. Each nodule was cut from the CT volume around its annotated center, resampled to 1-mm isotropic voxels, padded or cropped to 64 × 64 × 64 mm, and windowed from −1000 to 400 HU, scaled to [0, 1]. The network received the central 32-mm cube. Training used random flips, 90° rotations, shifts of up to 4 voxels, and small intensity changes.

### Network and source training

The network was a compact three-dimensional residual CNN [38] with 0.21 million parameters. It had a 16-channel input convolution, two residual blocks with 32 and 64 channels, each followed by max pooling, global average pooling, a 32-unit fully connected layer with dropout of 0.4, and a three-class output for the LIDC groups. Three source models (seeds 0 to 2) were trained on LIDC-IDRI for 60 epochs with AdamW [39] (learning rate 10^−3^, weight decay 10^−3^, batch size 32, cosine schedule with 5 warm-up epochs, class-weighted cross-entropy). The checkpoint with the best macro F1 score on a LIDC validation split of 110 patients was kept. The source models never saw LUNA25, NLST, or DLCS images.

### Model adaptation (target training)

For the binary target task, a linear layer mapped the three source outputs to two classes (benign, malignant). Four arms were trained on each target subset:

- *Scratch*: random initialization; all layers trained with a learning rate of 10^−3^.
- *Head retraining*: LIDC weights; convolutional layers frozen (batch-normalization statistics included); fully connected layers trained (10^−3^).
- *Last-block fine-tuning*: LIDC weights; the second residual block (10^−4^) and the fully connected layers (10^−3^) trained.
- *Full fine-tuning*: LIDC weights; all layers trained (10^−4^ for convolutional layers, 10^−3^ for fully connected layers).

All arms used the same optimizer, augmentation, batch size, and class-weighted loss as the source training. Small subsets contain too few cancers for a stable validation split. Therefore, no checkpoint was selected: each run trained for a fixed number of epochs, E = round(60/√f) for target fraction f (268, 190, 120, 85, and 60 epochs for 5%, 10%, 25%, 50%, and 100%), and the last epoch was used.

Amendment A1 concerned the new binary layer. In smoke tests on a 5% subset, a randomly initialized binary layer on top of the LIDC outputs sometimes converged to an inverted solution (held-out NLST AUC 0.36). For the three transfer arms, the binary layer was therefore initialized at the zero-shot decision of the source model: malignant output minus the mean of the benign and indeterminate outputs. The scratch arm kept a random layer. This change was recorded before the main runs.

### Target subsets

Target fractions were 5%, 10%, 25%, 50%, and 100% of the 2120 LUNA25 patients (106, 212, 530, 1060, and 2120 patients). For each seed, patients were randomly ordered once, and each subset contained the first patients of that order, so smaller subsets were nested within larger ones. All nodules of the selected patients were used. Seeds 0 to 2 set both the subset and the initialization; the transfer arms used the source model with the same seed. The 5% subsets contained 12 to 31 cancers, the 10% subsets 36 to 59, and the 25% subsets 145 to 158 (Table 1).

### Reference models

Three reference models used the same subsets. The *zero-shot LIDC model* applied the source models without target training; its score was the softmax probability of the malignant class. The *size-only model* was a logistic regression on the log of the automatic nodule diameter, measured in the same way in every dataset (largest sphere inside the −400 HU mask within 5 mm of the nodule center). The *FMCIB probe* was a logistic regression (regularization C = 3 × 10^−4^, class-balanced, fixed in advance) on frozen features of the FMCIB foundation model [23].

### Statistical analysis

The primary endpoint was the nodule-level area under the receiver operating characteristic curve (AUC) on held-out NLST for each arm and fraction. As prespecified, the scores of the three seeds were averaged, and the AUC of the averaged score was reported. To show what a single training run gives, the mean and standard deviation (SD) of the three single-run AUCs were also reported. Confidence intervals (CIs) came from 2000 bootstrap resamples of patients, keeping all nodules of a patient together [40]. The primary comparison was each transfer arm against scratch at the same fraction, using the paired difference over the same resamples. DLCS AUCs were computed at the patient level with a patient bootstrap. A prespecified equivalence criterion asked at which fraction the lower 95% bound of an arm's AUC exceeded the AUC of scratch with all data minus 0.02. Comparisons with the zero-shot model were not prespecified and are labeled post hoc. Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable [41].

### Software and use of AI tools

Analyses used Python 3.12, PyTorch 2.11, and scikit-learn 1.9 on one NVIDIA GeForce RTX 3060 graphics card (12 GB). Training took 19 to 268 s per run. Claude (Anthropic), a large language model, was used to help write analysis code and to draft and edit the manuscript. The authors checked all code, numbers, and text and take full responsibility for them.

## Results

### Data

The target subsets and test sets are summarized in Table 1. The held-out NLST set had 2617 nodules in 648 patients (745 malignant). DLCS had 1613 patients (144 with cancer).

### Held-out NLST

Results for all arms are given in Table 2 and Fig. 2a. With 106 target patients, every transfer arm was better than scratch. Scratch reached 0.848 (95% CI, 0.824–0.871). Head retraining reached 0.902, last-block fine-tuning 0.909, and full fine-tuning 0.904. The differences from scratch were +0.054 (95% CI, 0.030 to 0.076), +0.060 (95% CI, 0.040 to 0.080), and +0.056 (95% CI, 0.035 to 0.076) (Fig. 3a). With 212 patients, the gain was smaller: +0.021 (95% CI, 0.010 to 0.033) for last-block and +0.018 (95% CI, 0.006 to 0.028) for full fine-tuning, while head retraining did not differ from scratch (−0.007 (95% CI, −0.025 to 0.008)).

From 530 patients onward, last-block and full fine-tuning were equal to scratch (differences between −0.006 and +0.004). Scratch reached 0.926 (95% CI, 0.910–0.941) with 530 patients and 0.932 (95% CI, 0.917–0.946) with all 2120. Head retraining, in contrast, stayed near 0.91 and was worse than scratch at 530, 1060, and 2120 patients (−0.019 (95% CI, −0.033 to −0.007), −0.022 (95% CI, −0.036 to −0.011), and −0.024 (95% CI, −0.039 to −0.013)).

### Run-to-run variability

Single training runs varied much more without transfer (Fig. 3b). With 106 patients, single-run AUCs from scratch were 0.81, 0.71, and 0.78 (mean 0.767 ± 0.049), against 0.86, 0.86, and 0.89 for full fine-tuning (mean 0.869 ± 0.020). With 212 patients, they were 0.87, 0.87, and 0.79 and 0.89, 0.90, and 0.88. From 530 patients onward, the SD was 0.011 or less for every arm. Averaging three runs therefore hid much of the gap at small sizes: for a site that trains one model, the expected gain from full fine-tuning with 106 patients was about 0.10 AUC rather than 0.06.

### Reference models

The zero-shot LIDC model, with no target training, reached 0.869 (95% CI, 0.844–0.893), numerically higher than scratch with 106 patients. In a post hoc comparison on held-out NLST, fine-tuning on 106 patients improved on the zero-shot model (+0.036 (95% CI, 0.017 to 0.055) for full fine-tuning), and the improvement grew to +0.061 with all patients. The FMCIB probe reached 0.836 to 0.866 and was below scratch from 212 patients onward (−0.039 (95% CI, −0.054 to −0.025) at 212 patients). Size alone reached 0.719 (95% CI, 0.686–0.751).

### Equivalence criterion

The equivalence threshold was 0.912 (scratch with all data, 0.932, minus 0.02). Scratch met it from 1060 patients (lower bound 0.914). Full fine-tuning met it at 530 patients (lower bound 0.913) but not at 1060 (0.911). Last-block fine-tuning (0.907 at 530 patients) and head retraining never met it. For scratch, last-block, and full fine-tuning, all lower bounds from 530 patients onward lay within 0.01 of the threshold. The data therefore do not support a precise number of patients saved by transfer.

### External DLCS

On DLCS, all models reached lower AUCs than on held-out NLST (Table 2; Fig. 2b). With 106 patients, scratch reached 0.720 (95% CI, 0.671–0.765), and transfer helped: +0.046 (95% CI, 0.010 to 0.081) for last-block and +0.037 (95% CI, 0.003 to 0.069) for full fine-tuning. From 212 patients onward, no transfer arm was better than scratch, and all arms lay between 0.77 and 0.80. Last-block fine-tuning was slightly below scratch at 530 patients (−0.019 (95% CI, −0.038 to −0.002)). Size alone reached 0.719 (95% CI, 0.668–0.767), the zero-shot model 0.765 (95% CI, 0.719–0.809), and the FMCIB probe 0.746 to 0.788. In a post hoc comparison, fine-tuning on 106 or 212 patients did not improve on the zero-shot model on DLCS (−0.009 (95% CI, −0.035 to 0.015) and +0.008 (95% CI, −0.015 to 0.031) for full fine-tuning), whereas scratch with 106 patients was worse than it (−0.046 (95% CI, −0.085 to −0.007)).

## Discussion

Starting from a small CNN pretrained on public radiologist ratings helped when the target site had few outcome-labeled patients. With 106 patients (12 to 31 cancers), fine-tuning raised the held-out AUC by about 0.06 and made single runs far more stable. With 212 patients, the gain was about 0.02. From about 530 patients (about 150 cancers) onward, training from scratch was as good, and freezing the convolutional layers was worse. The external test confirmed the gain only at the smallest size.

These results agree with general findings on transfer learning: pretraining helps most when target data are scarce, and its benefit fades as the target set grows [13, 16, 18]. Our data add the size at which this happens for nodule malignancy on screening CT. Obreja et al. found that a nodule model trained on only part of the NLST data could be non-inferior to one trained on all of it [24]. Our curves show the same flattening and add the transfer arms, which raise the start of the curve but not its end.

The choice of what to retrain mattered more than expected. Head retraining was competitive with 106 patients but fell behind once more data were available. Features learned from radiologist ratings on LIDC-IDRI are therefore useful but not sufficient for outcome labels. Fine-tuning the last block or the whole network let the model adapt them, and the two did not differ. This agrees with transfer benchmarks in which fine-tuning generally outperformed fixed pretrained features [17, 19]. A practical rule follows: fine-tune at least the last block, with a lower learning rate for the pretrained layers.

The source labels are radiologist opinions, while the target labels are cancer outcomes. The zero-shot model, never trained on outcomes, still reached an AUC of 0.869 on held-out NLST. Ratings thus carry much of the information that outcome labels need. However, they are not the same: a few hundred outcome-labeled patients were enough to improve on the zero-shot model. We also found that a new output layer on top of the rating outputs could converge to an inverted solution in very small subsets. Initializing this layer at the source decision solved the problem. We report this because others reusing rating-trained models may meet the same failure.

The frozen foundation-model probe was weaker than the small task-specific network trained on the same patients. A frozen general-purpose encoder with a linear probe is therefore not a substitute for fine-tuning a task-specific model, at least for this task. Size alone reached about 0.72 on both test sets, so all learned models carried information beyond size.

The external results were weaker and less clear. On DLCS, all models reached 0.72 to 0.80, and transfer helped only with 106 patients. Even there, the fine-tuned models were no better than the unchanged LIDC model, so the gain over scratch came from the source model rather than from the target data. DLCS differs from NLST in scanners, period, and nodule annotation [36], and the shift from LUNA25 to DLCS affected all arms in a similar way. Transfer from LIDC-IDRI therefore did not make the models more robust to a new site; it only made them better with few target patients. Larger target sets did not improve DLCS performance beyond about 530 patients either, which suggests that the remaining gap is due to dataset shift rather than to training size [42, 43].

This study has limitations. First, the held-out NLST set comes from the same trial as LUNA25, so it tests new patients but not new scanners or populations; DLCS was added for this reason. Second, three seeds per fraction give a limited estimate of run-to-run variability, and the subsets at 5% differed in their number of cancers (12 to 31). Third, the training length was fixed by a rule rather than tuned; this is realistic for small sites but may favor some arms. Fourth, we tested one source dataset and one small network; larger networks or other sources may behave differently. Fifth, the malignant and benign nodules in the held-out set came partly from different annotation projects, which may make the task easier than in practice; this applies to all arms alike. Sixth, calibration and clinical decision thresholds were not studied.

## Conclusion

For a screening site that wants to train its own nodule malignancy model, fine-tuning a public model pretrained on LIDC-IDRI ratings is worthwhile when fewer than about 200 outcome-labeled patients are available. At least the last block should be fine-tuned. With more than about 500 patients, training from scratch is as good, and transfer from LIDC-IDRI does not by itself make the model more robust to a new institution.

<!--REFERENCES-->
1. The National Lung Screening Trial Research Team. Reduced Lung-Cancer Mortality with Low-Dose Computed Tomographic Screening. N Engl J Med. 2011;365:395-409. https://doi.org/10.1056/NEJMoa1102873
2. de Koning HJ, van der Aalst CM, de Jong PA, Scholten ET, Nackaerts K, Heuvelmans MA, et al. Reduced Lung-Cancer Mortality with Volume CT Screening in a Randomized Trial. N Engl J Med. 2020;382:503-513. https://doi.org/10.1056/NEJMoa1911793
3. MacMahon H, Naidich DP, Goo JM, Lee KS, Leung ANC, Mayo JR, et al. Guidelines for Management of Incidental Pulmonary Nodules Detected on CT Images: From the Fleischner Society 2017. Radiology. 2017;284:228-243. https://doi.org/10.1148/radiol.2017161659
4. Ardila D, Kiraly AP, Bharadwaj S, Choi B, Reicher JJ, Peng L, et al. End-to-end lung cancer screening with three-dimensional deep learning on low-dose chest computed tomography. Nat Med. 2019;25:954-961. https://doi.org/10.1038/s41591-019-0447-x
5. Venkadesh KV, Setio AAA, Schreuder A, Scholten ET, Chung K, Wille MMW, et al. Deep Learning for Malignancy Risk Estimation of Pulmonary Nodules Detected at Low-Dose Screening CT. Radiology. 2021;300:438-447. https://doi.org/10.1148/radiol.2021204433
6. Mikhael PG, Wohlwend J, Yala A, Karstens L, Xiang J, Takigami AK, et al. Sybil: A Validated Deep Learning Model to Predict Future Lung Cancer Risk From a Single Low-Dose Chest Computed Tomography. JCO. 2023;41:2191-2200. https://doi.org/10.1200/JCO.22.01345
7. Willemink MJ, Koszek WA, Hardell C, Wu J, Fleischmann D, Harvey H, et al. Preparing Medical Imaging Data for Machine Learning. Radiology. 2020;295:4-15. https://doi.org/10.1148/radiol.2020192224
8. Tan S, Zhang T, Deng Y, Nie Z, Wu X, Yan X, et al. A study for expert-informed active pulmonary nodule segmentation. Biomed Eng Lett. 2025;15:735-748. https://doi.org/10.1007/s13534-025-00474-8
9. Mert A. Enhanced dataset synthesis using conditional generative adversarial networks. Biomed Eng Lett. 2022;13:41-48. https://doi.org/10.1007/s13534-022-00251-x
10. Chen H, Liu Y, Liu C, Wang Q, Wang R. Lung nodule synthesis guided by customized multi-confidence masks. Biomed Eng Lett. 2025;15:917-927. https://doi.org/10.1007/s13534-025-00490-8
11. Xiao Z, Sun H, Liu F. Semi-supervised CT image segmentation via contrastive learning based on entropy constraints. Biomed Eng Lett. 2024;14:1023-1035. https://doi.org/10.1007/s13534-024-00387-y
12. Choi K. Self-supervised learning for CT image denoising and reconstruction: a review. Biomed Eng Lett. 2024;14:1207-1220. https://doi.org/10.1007/s13534-024-00424-w
13. Tajbakhsh N, Shin JY, Gurudu SR, Hurst RT, Kendall CB, Gotway MB, et al. Convolutional Neural Networks for Medical Image Analysis: Full Training or Fine Tuning? IEEE Trans Med Imaging. 2016;35:1299-1312. https://doi.org/10.1109/TMI.2016.2535302
14. Shin HC, Roth HR, Gao M, Lu L, Xu Z, Nogues I, et al. Deep Convolutional Neural Networks for Computer-Aided Detection: CNN Architectures, Dataset Characteristics and Transfer Learning. IEEE Trans Med Imaging. 2016;35:1285-1298. https://doi.org/10.1109/TMI.2016.2528162
15. Liu J, Jiao G. Cross-domain additive learning of new knowledge rather than replacement. Biomed Eng Lett. 2024;14:1137-1146. https://doi.org/10.1007/s13534-024-00399-8
16. Raghu M, Zhang C, Kleinberg J, Bengio S. Transfusion: Understanding Transfer Learning for Medical Imaging. arXiv [preprint]. 2019. https://doi.org/10.48550/arXiv.1902.07208
17. Kornblith S, Shlens J, Le QV. Do Better ImageNet Models Transfer Better? In: 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2019. p. 2656-2666. https://doi.org/10.1109/CVPR.2019.00277
18. He K, Girshick R, Dollar P. Rethinking ImageNet Pre-Training. In: 2019 IEEE/CVF International Conference on Computer Vision (ICCV). 2019. p. 4917-4926. https://doi.org/10.1109/ICCV.2019.00502
19. Hosseinzadeh Taher MR, Haghighi F, Gotway MB, Liang J. Large-scale benchmarking and boosting transfer learning for medical image analysis. Med Image Anal. 2025;102:103487. https://doi.org/10.1016/j.media.2025.103487
20. Kumar A, Raghunathan A, Jones R, Ma T, Liang P. Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. arXiv [preprint]. 2022. https://doi.org/10.48550/arXiv.2202.10054
21. Zhou Z, Sodha V, Pang J, Gotway MB, Liang J. Models Genesis. Med Image Anal. 2021;67:101840. https://doi.org/10.1016/j.media.2020.101840
22. Chen S, Ma K, Zheng Y. Med3D: Transfer Learning for 3D Medical Image Analysis. arXiv [preprint]. 2019. https://doi.org/10.48550/arXiv.1904.00625
23. Pai S, Bontempi D, Hadzic I, Prudente V, Sokač M, Chaunzwa TL, et al. Foundation model for cancer imaging biomarkers. Nat Mach Intell. 2024;6:354-367. https://doi.org/10.1038/s42256-024-00807-9
24. Obreja B, Bosma J, Venkadesh KV, Saghir Z, Prokop M, Jacobs C. Characterizing the Impact of Training Data on Generalizability: Application in Deep Learning to Estimate Lung Nodule Malignancy Risk. Radiol Artif Intell. 2025;7:e240636. https://doi.org/10.1148/ryai.240636
25. Tushar FI, Wang A, Dahal L, Samei E, Harowicz MR, Kalpathy-Cramer J, et al. Reproducible Benchmarking for Lung Nodule Detection and Malignancy Classification Across Multiple Low-Dose CT Datasets. arXiv [preprint]. 2024. https://doi.org/10.48550/arXiv.2405.04605
26. Chen JR, Hou KY, Wang YC, Lin SP, Mo YH, Peng SC, et al. Enhanced Malignancy Prediction of Small Lung Nodules in Different Populations Using Transfer Learning on Low-Dose Computed Tomography. Diagnostics. 2025;15:1460. https://doi.org/10.3390/diagnostics15121460
27. Veasey BP, Amini AA. Low-Rank Adaptation of Pre-Trained Large Vision Models for Improved Lung Nodule Malignancy Classification. IEEE Open J Eng Med Biol. 2025;6:296-304. https://doi.org/10.1109/ojemb.2025.3530841
28. Armato SG, McLennan G, Bidaut L, McNitt‐Gray MF, Meyer CR, Reeves AP, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A Completed Reference Database of Lung Nodules on CT Scans. Med Phys. 2011;38:915-931. https://doi.org/10.1118/1.3528204
29. Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Imaging Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14223624
30. Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Annotation Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14673658
31. Fedorov A, Longabaugh WJR, Pot D, Clunie DA, Pieper SD, Gibbs DL, et al. National Cancer Institute Imaging Data Commons: Toward Transparency, Reproducibility, and Scalability in Imaging Artificial Intelligence. Radiographics. 2023;43:e230180. https://doi.org/10.1148/rg.230180
32. National Lung Screening Trial Research Team. National Lung Screening Trial (NLST) [dataset]. The Cancer Imaging Archive; 2013. https://doi.org/10.7937/TCIA.HMQ8-J677
33. Krishnaswamy D, Clunie DA, Fedorov A. NLST-Sybil: Expert annotations of tumor regions in the NLST CT images [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.15643334
34. Krishnaswamy D, Clunie DA, Fedorov A. NLSTSeg: Expert lesion segmentations and radiomics features for NLST CT images [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.17362624
35. Renoust B, Baudot P, Voyton CM, Chikbouni D, Foriel T, Haddou Y, et al. LIDC-IDRI-like Multi-Reader annotations of lung nodules on NLST CT scans (LIDC-annot-NLST501) [dataset]. The Cancer Imaging Archive; 2026. https://doi.org/10.7937/Y2DX-E334
36. Wang AJ, Tushar FI, Harowicz MR, Tong BC, Lafata KJ, Tailor TD, et al. The Duke Lung Cancer Screening (DLCS) Dataset: A Reference Dataset of Annotated Low-Dose Screening Thoracic CT. Radiol Artif Intell. 2025;7:e240248. https://doi.org/10.1148/ryai.240248
37. Wang A, Tushar FI, Harowicz MR, Lafata KJ, Tailor TD, Lo JY. Duke Lung Cancer Screening Dataset 2024 [dataset]. Zenodo; 2024. https://doi.org/10.5281/zenodo.13799069
38. He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. In: 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016. p. 770-778. https://doi.org/10.1109/CVPR.2016.90
39. Loshchilov I, Hutter F. Decoupled Weight Decay Regularization. arXiv [preprint]. 2017. https://doi.org/10.48550/arXiv.1711.05101
40. Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman and Hall/CRC; 1994. https://doi.org/10.1201/9780429246593
41. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiol Artif Intell. 2024;6:e240300. https://doi.org/10.1148/ryai.240300
42. Varoquaux G, Cheplygina V. Machine learning for medical imaging: methodological failures and recommendations for the future. NPJ Digit Med. 2022;5:48. https://doi.org/10.1038/s41746-022-00592-y
43. Geirhos R, Jacobsen JH, Michaelis C, Zemel R, Brendel W, Bethge M, et al. Shortcut learning in deep neural networks. Nat Mach Intell. 2020;2:665-673. https://doi.org/10.1038/s42256-020-00257-z
<!--ENDREFS-->

## Statements and Declarations

**Funding** The authors declare that no funds, grants, or other support were received during the preparation of this manuscript.

**Competing interests** The authors have no relevant financial or non-financial interests to disclose.

**Author contributions** Quang-Tuyen Lai: study conception and design, software, data analysis, and first draft of the manuscript. Thanh-Nghia Nguyen: study design, supervision, and critical revision of the manuscript. Both authors read and approved the final manuscript.

**Ethics approval** This study used only publicly available, de-identified data. Ethics approval was not required.

**Consent to participate** Not applicable (public, de-identified data).

**Consent to publish** Not applicable. No images of individual patients are shown.

**Data availability** LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and DLCS are publicly available from the cited repositories.

**Code availability** The protocol, training and analysis code, and the subset definitions are available at https://github.com/2612108/lung-nodule-transfer-few-patients.

<!--TABLES-->

**Table 1** Target subsets of LUNA25 and test sets

| Set | Patients | Nodules | Malignant | Epochs |
|---|---|---|---|---|
| LUNA25 5% | 106 | 281–330 | 12–31 | 268 |
| LUNA25 10% | 212 | 598–638 | 36–59 | 190 |
| LUNA25 25% | 530 | 1510–1615 | 145–158 | 120 |
| LUNA25 50% | 1060 | 3015–3104 | 270–279 | 85 |
| LUNA25 100% | 2120 | 6163 | 555 | 60 |
| Held-out NLST | 648 | 2617 | 745 | – |
| DLCS | 1613 | – | 144 patients | – |

Ranges are over the three seeds. Malignant counts refer to nodules, except for DLCS (patients with cancer). DLCS, Duke Lung Cancer Screening; NLST, National Lung Screening Trial

**Table 2** Area under the curve by arm and number of target patients

| Arm | Patients | Held-out NLST AUC (95% CI) | Single-run AUC | DLCS AUC (95% CI) |
|---|---|---|---|---|
| Scratch | 106 | 0.848 (0.824–0.871) | 0.767 ± 0.049 | 0.720 (0.671–0.765) |
|  | 212 | 0.892 (0.870–0.913) | 0.845 ± 0.046 | 0.777 (0.733–0.818) |
|  | 530 | 0.926 (0.910–0.941) | 0.910 ± 0.009 | 0.796 (0.752–0.837) |
|  | 1060 | 0.931 (0.914–0.946) | 0.922 ± 0.005 | 0.794 (0.749–0.835) |
|  | 2120 | 0.932 (0.917–0.946) | 0.927 ± 0.004 | 0.787 (0.739–0.830) |
| Head retraining | 106 | 0.902 (0.880–0.921)^a^ | 0.882 ± 0.017 | 0.766 (0.717–0.812)^a^ |
|  | 212 | 0.885 (0.861–0.907) | 0.865 ± 0.009 | 0.776 (0.726–0.821) |
|  | 530 | 0.907 (0.885–0.926)^a^ | 0.897 ± 0.010 | 0.776 (0.728–0.820) |
|  | 1060 | 0.908 (0.887–0.927)^a^ | 0.900 ± 0.010 | 0.777 (0.731–0.821) |
|  | 2120 | 0.907 (0.886–0.926)^a^ | 0.900 ± 0.003 | 0.774 (0.727–0.818) |
| Last-block fine-tuning | 106 | 0.909 (0.890–0.926)^a^ | 0.877 ± 0.027 | 0.766 (0.714–0.813)^a^ |
|  | 212 | 0.914 (0.894–0.932)^a^ | 0.887 ± 0.012 | 0.779 (0.734–0.822) |
|  | 530 | 0.925 (0.907–0.942) | 0.915 ± 0.011 | 0.777 (0.729–0.820)^a^ |
|  | 1060 | 0.926 (0.907–0.942) | 0.918 ± 0.011 | 0.781 (0.733–0.824) |
|  | 2120 | 0.926 (0.907–0.942) | 0.920 ± 0.006 | 0.773 (0.726–0.819) |
| Full fine-tuning | 106 | 0.904 (0.885–0.922)^a^ | 0.869 ± 0.020 | 0.756 (0.704–0.803)^a^ |
|  | 212 | 0.910 (0.889–0.929)^a^ | 0.890 ± 0.010 | 0.773 (0.725–0.816) |
|  | 530 | 0.930 (0.913–0.945) | 0.915 ± 0.011 | 0.787 (0.742–0.829) |
|  | 1060 | 0.928 (0.911–0.944) | 0.919 ± 0.010 | 0.791 (0.747–0.832) |
|  | 2120 | 0.929 (0.913–0.945) | 0.924 ± 0.008 | 0.780 (0.734–0.825) |
| FMCIB probe | 106 | 0.836 (0.809–0.862) | 0.816 ± 0.036 | 0.746 (0.698–0.790) |
|  | 212 | 0.854 (0.829–0.877)^a^ | 0.827 ± 0.021 | 0.768 (0.722–0.810) |
|  | 530 | 0.859 (0.833–0.883)^a^ | 0.848 ± 0.003 | 0.785 (0.740–0.826) |
|  | 1060 | 0.866 (0.842–0.888)^a^ | 0.861 ± 0.003 | 0.788 (0.743–0.830) |
|  | 2120 | 0.863 (0.839–0.886)^a^ | 0.863 ± 0.000 | 0.785 (0.740–0.827) |

AUCs are for the scores averaged over three seeds, with patient-bootstrap 95% confidence intervals. Single-run values are mean ± standard deviation of the three single-run AUCs. Held-out NLST is at the nodule level and DLCS at the patient level (maximum nodule score). Zero-shot LIDC: source model without target training (held-out NLST 0.869; DLCS 0.765). Size only: 0.719 and 0.719. ^a^ Differs from scratch at the same size (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers

<!--FIGURES-->

**Fig. 1** Study design. A compact three-dimensional CNN pretrained on LIDC-IDRI radiologist ratings was adapted to nested patient subsets of LUNA25 with three transfer strategies and compared with training from scratch and three reference models. All models were tested on held-out NLST patients not in LUNA25 and on the external DLCS dataset

**Fig. 2** Area under the curve (AUC) against the number of LUNA25 training patients on (a) held-out NLST, nodule level, and (b) external DLCS, patient level. Points are the AUCs of scores averaged over three seeds; bars are patient-bootstrap 95% confidence intervals. Horizontal lines show the zero-shot LIDC model and the size-only model trained on all patients. Points are slightly offset horizontally for readability

**Fig. 3** (a) Paired AUC difference between each transfer arm and scratch at the same number of patients on held-out NLST, with patient-bootstrap 95% confidence intervals; the gray band marks ±0.02. (b) Standard deviation of single-run AUCs across the three seeds on held-out NLST
