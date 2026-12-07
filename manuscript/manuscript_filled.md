# Fine-tuning a rating-pretrained lung nodule model with few local patients: comparison with training from scratch, the unchanged model, and nodule size

Quang-Tuyen Lai^1^ (ORCID 0009-0003-9898-9696), Thanh-Nghia Nguyen^1,*^ (ORCID 0000-0001-7366-2257)

^1^ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

^*^ Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn

**Acknowledgments** The authors thank the teams that built and shared the LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and Duke Lung Cancer Screening datasets.

## Abstract

**Purpose** A screening site that wants its own nodule malignancy model often has only a few hundred patients with known outcomes. We asked whether such a site gains from fine-tuning a model pretrained on public radiologist ratings. We compared fine-tuning with training from scratch, with the unchanged model, and with nodule size.

**Methods** A three-dimensional convolutional network pretrained on LIDC-IDRI ratings was fine-tuned, or a network was trained from scratch, on 100 to about 1290 patients of the Duke Lung Cancer Screening dataset (1613 patients, 144 with cancer). Patient-level area under the curve (AUC) was estimated by five-fold cross-fitting repeated three times. Comparators were the unchanged (zero-shot) model, models trained on 2120 LUNA25 patients, and the annotated nodule diameter. A secondary analysis trained on LUNA25 and tested on held-out National Lung Screening Trial patients.

**Results** With 100 local patients, last-block fine-tuning reached an AUC of 0.737, against 0.639 from scratch (difference +0.098; 95% CI, 0.064 to 0.132). It was below the zero-shot model (0.762; difference −0.026; 95% CI, −0.049 to −0.004). No locally trained model exceeded the zero-shot model at any size. Diameter alone reached 0.789, and no model or combination exceeded it by more than 0.013. In the secondary analysis, diameter reached 0.978 and exceeded every model.

**Conclusion** With about 100 local patients, fine-tuning beat training from scratch but not the unchanged pretrained model, and no approach beat nodule size. Local models should be compared with the unchanged model and with size before use.

**Keywords** Lung neoplasms · Pulmonary nodule · Transfer learning · Deep learning · Computed tomography · Sample size

## Introduction

Low-dose computed tomography (CT) screening reduces lung cancer mortality [1, 2], but most screen-detected nodules are benign. Nodule size is the main factor in current management rules [3, 4]. Deep learning models estimate nodule malignancy with high discrimination when they are trained on thousands of screening examinations [5–7]. Most hospitals and screening programs cannot assemble such data. Labels need pathology or long follow-up, and expert annotation is costly [8, 9]. A new site may have only a few hundred patients with known outcomes.

When labels are scarce, one remedy is more training data, by synthesis [10, 11] or by semi-supervised and self-supervised learning [12, 13]. Another is transfer learning, which adapts a model trained on another dataset [14, 15]. Its value depends on the target size, the similarity of source and target tasks, and how much of the network is retrained [16–19]. Retraining only the output layer keeps the source features. Full fine-tuning can adapt them but may also distort them [20]. For three-dimensional CT, Models Genesis and the FMCIB foundation model have been proposed as starting points [21, 22].

For lung nodules, the evidence is incomplete. Obreja et al. measured how performance grows with the size of the training set, but without transfer [23]. Tushar et al. compared pretrained starting points across screening datasets at a single training size [24]. Other studies transferred models between populations or compared adaptation methods, again at one size [25, 26]. Most studies compare fine-tuning only with training from scratch. A site, however, has two simpler options. It can use a pretrained model as it is, with no local training. It can also rank nodules by size alone. A local model is useful only if it beats both. In addition, the largest public nodule dataset, LIDC-IDRI, carries radiologist ratings of suspected malignancy rather than confirmed diagnoses [27]. Whether a model trained on such ratings is a useful starting point at a new site has not been measured across training sizes.

We asked three questions. With how many local patients does fine-tuning a rating-pretrained model beat training from scratch? With how many does it beat the unchanged model? Does any model beat nodule size? We answered them with a learning curve on a screening dataset from one institution, under a written protocol.

## Materials and methods

### Study design and protocol history

The study followed a written protocol that fixed the data, training settings, arms, and analyses before any training run (repository commit 98aa337). The original design trained on random patient subsets of LUNA25 and tested on held-out National Lung Screening Trial (NLST) patients. Three amendments followed, each recorded before the runs it affects. Amendment A1 (commit 8da03e2) set the initialization of the new output layer after smoke tests. Amendment A2 (commit f384751) followed the first results. It made the AUC of a single training run the estimand and added the unchanged (zero-shot) model as a comparator. An internal review of those results then found that the held-out NLST set could be separated almost perfectly by annotated nodule diameter. Its malignant and benign lesions came from different annotation projects. Amendment A3 (commit f66d88f) therefore made a learning curve within the Duke Lung Cancer Screening (DLCS) dataset the primary analysis. A3 was written before any model was trained on DLCS. The AUCs of the zero-shot model, the LUNA25-trained models, and diameter on DLCS were already known at that time. The LUNA25 learning curve is reported as a secondary analysis. Fig. 1 summarizes the design.

### Data

*Source data.* In LIDC-IDRI, up to four radiologists marked nodules of 3 mm or larger on thoracic CT and rated their likelihood of malignancy from 1 to 5 [27]. Nodules were grouped by the mean rating into benign (below 2.5), indeterminate (2.5 to below 3.5), and malignant (3.5 or higher). The source model used 733 patients with 2259 nodules. Patients with a pathology diagnosis record were kept out of source training for a separate analysis.

*Primary target data.* DLCS contains annotated nodules on one screening CT per patient from Duke University Health System [28, 29]. It had 1613 patients with 2487 nodules. A nodule was malignant if the dataset labeled it as cancer (264 nodules), and a patient was positive if any nodule was malignant (144 patients). The patient diameter was the largest annotated in-plane size of any of the patient's nodules.

*Secondary data.* LUNA25 is a public set of nodules from NLST participants [30, 31]. It contains 2120 patients with 6163 nodules, 555 of them labeled malignant from the NLST outcome. The held-out NLST test set used CT series and three annotation collections from the Imaging Data Commons [32, 33]. Malignant lesions came from NLST-Sybil [7, 34] and NLSTSeg [35]. Benign lesions were LIDC-protocol nodules from LIDC-annot-NLST501 [36] in participants without lung cancer. LIDC-protocol nodules within 10 mm of a cancer annotation in the same series were also malignant. All LUNA25 participants were removed. The set had 648 patients with 2617 nodules, 745 malignant, in 347 patients with cancer. Duplicate cancer annotations were merged within a series only. Median diameters were 5 mm for benign nodules and 32 and 14 mm for NLST-Sybil and NLSTSeg cancers. A LIDC-protocol subset (356 patients, 1938 nodules, 66 malignant) contained only nodules marked by the same readers.

### Preprocessing and network

The same preprocessing was applied to all datasets. Each nodule was cut from the CT volume around its annotated center, resampled to 1-mm isotropic voxels, and padded or cropped to 64 × 64 × 64 mm. Intensities were windowed from −1000 to 400 HU and scaled to [0, 1]. The network received the central 32-mm cube. Training used random flips, 90° rotations, shifts of up to 4 voxels, and small intensity changes.

The network was a compact three-dimensional residual CNN [37] with 0.21 million parameters; compact networks have also been proposed for other medical image tasks [38]. It had a 16-channel input convolution and two residual blocks with 32 and 64 channels, each followed by max pooling. Global average pooling, a 32-unit fully connected layer with dropout of 0.4, and a three-class output followed. Three source models were trained on LIDC-IDRI for 60 epochs with AdamW [39]. Settings were a learning rate of 10^−3^, weight decay of 10^−3^, batch size 32, a cosine schedule with 5 warm-up epochs, and class-weighted cross-entropy. The checkpoint with the best macro F1 score on a LIDC validation split of 110 patients was kept. The source models never saw LUNA25, NLST, or DLCS images.

### Model adaptation

For the binary task, a linear layer mapped the three source outputs to two classes. Under A1, this layer started at the zero-shot decision of the source model: the malignant output minus the mean of the other two outputs. The arms were:

- *Scratch*: random initialization; all layers trained with a learning rate of 10^−3^.
- *Last-block fine-tuning*: LIDC weights; the second residual block (10^−4^) and the fully connected layers (10^−3^) trained.
- *Full fine-tuning*: LIDC weights; all layers trained (10^−4^ for convolutional layers, 10^−3^ for fully connected layers).
- *Head retraining* (secondary analysis only): LIDC weights; only the fully connected layers trained (10^−3^).

All arms used the same optimizer, augmentation, batch size, and class-weighted loss as source training. Small subsets contain too few cancers for a validation split, so no checkpoint was selected. Each run trained for a fixed number of epochs, E = round(60 × √(2120/n)) for n training patients, and the last epoch was used.

### Primary analysis: learning curve within DLCS

DLCS patients were split into five folds, stratified by cancer status. For each held-out fold, the other four folds formed the training pool. The pool was randomly ordered, and the first 100, 200, 400, or 800 patients, or all of them, formed nested training subsets. Each model scored the patients of the held-out fold. The scores of the five held-out folds were pooled, so every patient was scored by a model that never saw them. The whole procedure was repeated three times with new folds. This gave 225 runs (3 arms × 5 sizes × 5 folds × 3 repeats). Table 1 gives the subset composition; the number of cancer patients in 100-patient subsets ranged from 3 to 15. Run seeds and source checkpoints varied across folds and repeats.

Comparators used the same patients. The *zero-shot model* applied each of the three source models without target training. Its score was the softmax probability of the malignant class, which ranks nodules similarly to, but not exactly like, the A1 decision. *LUNA25-trained models* were the scratch and full fine-tuning models trained on all 2120 LUNA25 patients in the secondary analysis (ten runs each), with no DLCS training. *Diameter* was the patient diameter defined above. To test whether a model adds to size, two combinations were formed for each model. One was a logistic regression on log diameter and the logit of the model score, fitted on the training pool of each fold. The other was the mean of the within-fold ranks of diameter and model score, which needs no fitting.

### Secondary analysis: LUNA25 learning curve

Target fractions were 5%, 10%, 25%, 50%, and 100% of the 2120 LUNA25 patients (106 to 2120 patients). For each of ten subset indices, patients were randomly ordered once, and nested subsets were formed. Run k used subset k, seed k, and source model k mod 3. All arms were tested on held-out NLST at the nodule level and on its LIDC-protocol subset. A sensitivity analysis repeated the transfer arms at 5% and 10% with a random output layer and a sign check on training data. The diameter reference was the annotated diameter.

### Statistical analysis

The primary endpoint was the patient-level AUC on DLCS. The patient score was the maximum nodule score. For each arm and size, we report the mean of the three repeat AUCs. Its 95% confidence interval (CI) came from 2000 bootstrap resamples of patients [40]. The same resamples were used for all arms, so differences are paired. This CI reflects patient sampling; the spread across repeats is reported separately. Comparisons were each fine-tuning arm against scratch, and every model against the zero-shot model and against diameter. A difference was called significant if its 95% CI excluded 0. CIs that contained 0 were not taken as evidence of equivalence. AUCs were also computed within patient diameter strata (<8, 8 to <15, and ≥15 mm), which A3 fixed. The combinations with diameter were secondary.

In the secondary analysis, the estimand was the mean AUC of ten single runs. A two-level bootstrap with 2000 replicates resampled runs and then patients. Patient-level AUC and diameter strata on held-out NLST used 1000 replicates. No correction for multiplicity was applied. Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable [41].

### Software and use of AI tools

Analyses used Python 3.12, PyTorch 2.11, and scikit-learn 1.9 on one NVIDIA GeForce RTX 3060 graphics card (12 GB). A DLCS run took 12 to 111 s. Claude (Anthropic), a large language model, was used to help write analysis code and to draft and edit the manuscript. The authors checked all code, numbers, and text and take full responsibility for them.

## Results

### Primary analysis: DLCS

All 225 runs were completed. Table 2 gives the AUCs, and Figs. 2 and 3 show the learning curves and paired differences.

*Against scratch.* With 100 patients, scratch reached 0.639 (95% CI, 0.604–0.672). Last-block and full fine-tuning reached 0.737 and 0.720, with differences of +0.098 (95% CI, 0.064 to 0.132) and +0.081 (95% CI, 0.050 to 0.112). With 200 patients, the gains were +0.056 and +0.040, both significant. From 400 patients onward, fine-tuning and scratch did not differ (−0.013 to +0.014). Repeat AUCs ranged from 0.619 to 0.659 for scratch and 0.720 to 0.759 for last-block fine-tuning with 100 patients.

*Against the unchanged model.* The zero-shot model reached 0.762 (95% CI, 0.719–0.803) with no local training. With 100 patients, both fine-tuning arms were below it (−0.026 (95% CI, −0.049 to −0.004) for last-block and −0.043 (95% CI, −0.072 to −0.014) for full fine-tuning). From 200 patients onward, fine-tuned models did not differ from it (−0.009 to +0.017). Scratch was below it with 100 and 200 patients. With all patients, scratch reached 0.788, a difference of +0.026 (95% CI, −0.00002 to 0.054). Models trained on 2120 LUNA25 patients reached 0.788 (scratch) and 0.778 (full fine-tuning), also not different from the zero-shot model.

*Against diameter.* Diameter alone reached 0.789 (95% CI, 0.746–0.826). No model exceeded it at any size. Models trained on 100 patients, and scratch and full fine-tuning with up to 400 patients, were below it (Fig. 3c). The best locally trained model was scratch with all patients (0.788; difference −0.001 (95% CI, −0.025 to 0.023)). Logistic combinations with diameter did not exceed diameter alone (−0.162 to +0.002). Rank averages exceeded it only for scratch with all patients (+0.013 (95% CI, 0.001 to 0.025)).

*Diameter strata* (Online Resource 1, Table S1). Below 8 mm (1151 patients, 42 with cancer), all AUCs were low, from 0.554 to 0.622; diameter reached 0.622. From 8 to <15 mm (302 patients, 50 with cancer), the zero-shot model and models trained on 400 or more patients had higher AUCs than diameter (0.658). An example is 0.721 for full fine-tuning with all patients, but no difference was significant. At 15 mm or more (160 patients, 52 with cancer), fine-tuning with 800 or more patients exceeded the zero-shot model (+0.064 to +0.089). Only the LUNA25-trained scratch model exceeded diameter in a stratum (+0.121 (95% CI, 0.027 to 0.217) at ≥15 mm).

### Secondary analysis: LUNA25 learning curve

All 200 main runs and 60 sensitivity runs were completed (Online Resource 1, Tables S2 to S4; Fig. 4). On held-out NLST, full fine-tuning with 106 patients reached 0.867, against 0.793 from scratch (+0.074) and 0.863 for the zero-shot model (+0.004). Fine-tuning exceeded the zero-shot model from 530 patients (+0.043 to +0.061). The annotated diameter, however, reached 0.978 (95% CI, 0.970–0.985), above every model by at least 0.051. At the patient level, diameter reached 0.948 (95% CI, 0.932–0.963). On the LIDC-protocol subset, diameter reached 0.950 and the zero-shot model 0.952; no fine-tuned model exceeded the zero-shot model (−0.034 to +0.010). Thus the held-out NLST set mainly measured how well a model recovers lesion size. Within 10–20-mm nodules, the zero-shot model was better than scratch and fine-tuned models trained on 106 to 530 patients. With a random output layer, four of 20 head and last-block runs with 106 patients had an AUC below 0.75, two of them near-inverted (AUC 0.40 and 0.41).

## Discussion

At a screening site with about 100 patients with known outcomes, fine-tuning a CNN pretrained on public radiologist ratings beat training from scratch. It did not beat the pretrained model used as it was, and was in fact slightly worse. With 200 or more patients, fine-tuned, scratch, and unchanged models did not differ. No model, trained locally or on 2120 external patients, beat the annotated nodule diameter.

Against scratch, our results agree with prior work: pretraining helps most when target data are scarce [14, 16, 18, 23]. However, scratch with 100 patients is a weak model, so a gain over it says little. The more useful reference is the unchanged pretrained model, which needs no local labels. Fine-tuning on 100 patients, of whom between 3 and 15 had cancer, moved the model away from it and lowered the AUC. With few cancers, fine-tuning seems to add noise rather than local knowledge.

The size result has two sides. Diameter is a strong and well-known predictor [3, 4], and the CNN sees nodule size in its input. A model may therefore learn mainly size, and our models did not rank patients better than size did. Within strata, however, the models held some information beyond size. In nodules of 8 mm or more, their AUCs were higher than those of diameter, and fine-tuning with 800 or more patients improved on the zero-shot model in large nodules. These within-stratum gains were small and uncertain. In nodules below 8 mm, which made up most patients, no approach worked well.

The secondary analysis shows how a test set can mislead. On held-out NLST, models trained on LUNA25 beat the zero-shot model by up to 0.06 AUC from 530 patients. Yet diameter alone reached 0.98 there, because benign and malignant lesions came from different annotation projects and differed in size. On such a test set, a gain mainly shows that a model has learned size and the cues of the cancer annotation projects. Shifts of this kind are a known source of overestimated performance [42, 43]. We therefore suggest that learning-curve and transfer studies report a size reference on the same test set.

Two further points concern method. First, averaging the scores of models trained on different subsets raised the held-out NLST AUC with 106 patients from 0.867 to 0.904 in our first analysis. Such an ensemble uses more than 106 patients, so single runs over many subsets should be reported. Second, the new output layer needed care: with a random initialization, partly frozen models sometimes converged to near-inverted solutions that a sign check on training data did not detect.

For practice, these results suggest that a site should first test an available pretrained model and nodule size on its own data. With a few hundred patients, local fine-tuning is unlikely to improve on them. If it is tried, at least the last block should be fine-tuned, and the result should be compared with both references on held-out local patients.

This study has limitations. First, DLCS comes from one institution with 144 cancer patients. Our CIs cannot exclude differences of about 0.02 to 0.03 AUC, and the bootstrap does not include the variation between training runs. Second, A3 was written after the NLST results and the DLCS reference AUCs were known, although before any DLCS training. Third, all arms used one fixed training rule; scratch was not tuned, and we tested one source dataset and one small network. Larger pretrained or foundation models [21, 22] may behave differently. Fourth, diameter came from the expert annotation. An automatic diameter would likely be weaker, so models may compare better with it in practice. Fifth, there was no correction for multiplicity, and calibration was not studied.

## Conclusion

With about 100 local patients, fine-tuning a model pretrained on LIDC-IDRI ratings beat training from scratch. It did not beat the unchanged pretrained model, and no model beat the annotated nodule diameter at any training size. Before a site trains or fine-tunes a nodule model, it should test the unchanged model and nodule size on its own patients.

<!--REFERENCES-->
1. The National Lung Screening Trial Research Team. Reduced Lung-Cancer Mortality with Low-Dose Computed Tomographic Screening. N Engl J Med. 2011;365:395-409. https://doi.org/10.1056/NEJMoa1102873
2. de Koning HJ, van der Aalst CM, de Jong PA, Scholten ET, Nackaerts K, Heuvelmans MA, et al. Reduced Lung-Cancer Mortality with Volume CT Screening in a Randomized Trial. N Engl J Med. 2020;382:503-513. https://doi.org/10.1056/NEJMoa1911793
3. MacMahon H, Naidich DP, Goo JM, Lee KS, Leung ANC, Mayo JR, et al. Guidelines for Management of Incidental Pulmonary Nodules Detected on CT Images: From the Fleischner Society 2017. Radiology. 2017;284:228-243. https://doi.org/10.1148/radiol.2017161659
4. McWilliams A, Tammemagi MC, Mayo JR, Roberts H, Liu G, Soghrati K, et al. Probability of Cancer in Pulmonary Nodules Detected on First Screening CT. N Engl J Med. 2013;369:910-919. https://doi.org/10.1056/NEJMoa1214726
5. Ardila D, Kiraly AP, Bharadwaj S, Choi B, Reicher JJ, Peng L, et al. End-to-end lung cancer screening with three-dimensional deep learning on low-dose chest computed tomography. Nat Med. 2019;25:954-961. https://doi.org/10.1038/s41591-019-0447-x
6. Venkadesh KV, Setio AAA, Schreuder A, Scholten ET, Chung K, Wille MMW, et al. Deep Learning for Malignancy Risk Estimation of Pulmonary Nodules Detected at Low-Dose Screening CT. Radiology. 2021;300:438-447. https://doi.org/10.1148/radiol.2021204433
7. Mikhael PG, Wohlwend J, Yala A, Karstens L, Xiang J, Takigami AK, et al. Sybil: A Validated Deep Learning Model to Predict Future Lung Cancer Risk From a Single Low-Dose Chest Computed Tomography. JCO. 2023;41:2191-2200. https://doi.org/10.1200/JCO.22.01345
8. Willemink MJ, Koszek WA, Hardell C, Wu J, Fleischmann D, Harvey H, et al. Preparing Medical Imaging Data for Machine Learning. Radiology. 2020;295:4-15. https://doi.org/10.1148/radiol.2020192224
9. Tan S, Zhang T, Deng Y, Nie Z, Wu X, Yan X, et al. A study for expert-informed active pulmonary nodule segmentation. Biomed Eng Lett. 2025;15:735-748. https://doi.org/10.1007/s13534-025-00474-8
10. Mert A. Enhanced dataset synthesis using conditional generative adversarial networks. Biomed Eng Lett. 2023;13:41-48. https://doi.org/10.1007/s13534-022-00251-x
11. Chen H, Liu Y, Liu C, Wang Q, Wang R. Lung nodule synthesis guided by customized multi-confidence masks. Biomed Eng Lett. 2025;15:917-927. https://doi.org/10.1007/s13534-025-00490-8
12. Xiao Z, Sun H, Liu F. Semi-supervised CT image segmentation via contrastive learning based on entropy constraints. Biomed Eng Lett. 2024;14:1023-1035. https://doi.org/10.1007/s13534-024-00387-y
13. Choi K. Self-supervised learning for CT image denoising and reconstruction: a review. Biomed Eng Lett. 2024;14:1207-1220. https://doi.org/10.1007/s13534-024-00424-w
14. Tajbakhsh N, Shin JY, Gurudu SR, Hurst RT, Kendall CB, Gotway MB, et al. Convolutional Neural Networks for Medical Image Analysis: Full Training or Fine Tuning? IEEE Trans Med Imaging. 2016;35:1299-1312. https://doi.org/10.1109/TMI.2016.2535302
15. Liu J, Jiao G. Cross-domain additive learning of new knowledge rather than replacement. Biomed Eng Lett. 2024;14:1137-1146. https://doi.org/10.1007/s13534-024-00399-8
16. Raghu M, Zhang C, Kleinberg J, Bengio S. Transfusion: understanding transfer learning for medical imaging. In: Advances in Neural Information Processing Systems 32 (NeurIPS 2019). 2019. p. 3347-57. https://doi.org/10.48550/arXiv.1902.07208
17. Kornblith S, Shlens J, Le QV. Do Better ImageNet Models Transfer Better? In: 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2019. p. 2656-2666. https://doi.org/10.1109/CVPR.2019.00277
18. He K, Girshick R, Dollar P. Rethinking ImageNet Pre-Training. In: 2019 IEEE/CVF International Conference on Computer Vision (ICCV). 2019. p. 4917-4926. https://doi.org/10.1109/ICCV.2019.00502
19. Hosseinzadeh Taher MR, Haghighi F, Gotway MB, Liang J. Large-scale benchmarking and boosting transfer learning for medical image analysis. Med Image Anal. 2025;102:103487. https://doi.org/10.1016/j.media.2025.103487
20. Kumar A, Raghunathan A, Jones R, Ma T, Liang P. Fine-tuning can distort pretrained features and underperform out-of-distribution. In: International Conference on Learning Representations (ICLR 2022). 2022. https://doi.org/10.48550/arXiv.2202.10054
21. Zhou Z, Sodha V, Pang J, Gotway MB, Liang J. Models Genesis. Med Image Anal. 2021;67:101840. https://doi.org/10.1016/j.media.2020.101840
22. Pai S, Bontempi D, Hadzic I, Prudente V, Sokač M, Chaunzwa TL, et al. Foundation model for cancer imaging biomarkers. Nat Mach Intell. 2024;6:354-367. https://doi.org/10.1038/s42256-024-00807-9
23. Obreja B, Bosma J, Venkadesh KV, Saghir Z, Prokop M, Jacobs C. Characterizing the Impact of Training Data on Generalizability: Application in Deep Learning to Estimate Lung Nodule Malignancy Risk. Radiol Artif Intell. 2025;7:e240636. https://doi.org/10.1148/ryai.240636
24. Tushar FI, Wang A, Dahal L, Samei E, Harowicz MR, Kalpathy-Cramer J, et al. Reproducible Benchmarking for Lung Nodule Detection and Malignancy Classification Across Multiple Low-Dose CT Datasets. arXiv [preprint]. 2024. https://doi.org/10.48550/arXiv.2405.04605
25. Chen JR, Hou KY, Wang YC, Lin SP, Mo YH, Peng SC, et al. Enhanced Malignancy Prediction of Small Lung Nodules in Different Populations Using Transfer Learning on Low-Dose Computed Tomography. Diagnostics. 2025;15:1460. https://doi.org/10.3390/diagnostics15121460
26. Veasey BP, Amini AA. Low-Rank Adaptation of Pre-Trained Large Vision Models for Improved Lung Nodule Malignancy Classification. IEEE Open J Eng Med Biol. 2025;6:296-304. https://doi.org/10.1109/ojemb.2025.3530841
27. Armato SG, McLennan G, Bidaut L, McNitt‐Gray MF, Meyer CR, Reeves AP, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A Completed Reference Database of Lung Nodules on CT Scans. Med Phys. 2011;38:915-931. https://doi.org/10.1118/1.3528204
28. Wang AJ, Tushar FI, Harowicz MR, Tong BC, Lafata KJ, Tailor TD, et al. The Duke Lung Cancer Screening (DLCS) Dataset: A Reference Dataset of Annotated Low-Dose Screening Thoracic CT. Radiol Artif Intell. 2025;7:e240248. https://doi.org/10.1148/ryai.240248
29. Wang A, Tushar FI, Harowicz MR, Lafata KJ, Tailor TD, Lo JY. Duke Lung Cancer Screening Dataset 2024 [dataset]. Zenodo; 2024. https://doi.org/10.5281/zenodo.13799069
30. Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Imaging Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14223624
31. Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Annotation Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14673658
32. Fedorov A, Longabaugh WJR, Pot D, Clunie DA, Pieper SD, Gibbs DL, et al. National Cancer Institute Imaging Data Commons: Toward Transparency, Reproducibility, and Scalability in Imaging Artificial Intelligence. Radiographics. 2023;43:e230180. https://doi.org/10.1148/rg.230180
33. National Lung Screening Trial Research Team. National Lung Screening Trial (NLST) [dataset]. The Cancer Imaging Archive; 2013. https://doi.org/10.7937/TCIA.HMQ8-J677
34. Krishnaswamy D, Clunie DA, Fedorov A. NLST-Sybil: Expert annotations of tumor regions in the NLST CT images [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.15643334
35. Krishnaswamy D, Clunie DA, Fedorov A. NLSTSeg: Expert lesion segmentations and radiomics features for NLST CT images [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.17362624
36. Renoust B, Baudot P, Voyton CM, Chikbouni D, Foriel T, Haddou Y, et al. LIDC-IDRI-like Multi-Reader annotations of lung nodules on NLST CT scans (LIDC-annot-NLST501) [dataset]. The Cancer Imaging Archive; 2026. https://doi.org/10.7937/Y2DX-E334
37. He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. In: 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016. p. 770-778. https://doi.org/10.1109/CVPR.2016.90
38. D’Souza G, Siddalingaswamy PC, Pandya MA. AlterNet-K: a small and compact model for the detection of glaucoma. Biomed Eng Lett. 2024;14:23-33. https://doi.org/10.1007/s13534-023-00307-6
39. Loshchilov I, Hutter F. Decoupled weight decay regularization. In: International Conference on Learning Representations (ICLR 2019). 2019. https://doi.org/10.48550/arXiv.1711.05101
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

**Data availability** LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and DLCS are publicly available from the cited repositories. The list of held-out NLST lesions is available in the code repository. DLCS-derived data are not redistributed under the dataset license.

**Code availability** The protocol with its amendments, the training and analysis code, and the subset definitions are available at https://github.com/2612108/lung-nodule-transfer-few-patients.

<!--TABLES-->

**Table 1** Training subsets and test sets

| Set | Patients | Cancer patients | Nodules | Malignant nodules | Epochs |
|---|---|---|---|---|---|
| DLCS 100 | 100 | 3–15 | 144–170 | 4–32 | 276 |
| DLCS 200 | 200 | 12–28 | 297–329 | 24–52 | 195 |
| DLCS 400 | 400 | 29–45 | 602–641 | 52–80 | 138 |
| DLCS 800 | 800 | 61–80 | 1206–1259 | 115–145 | 98 |
| DLCS all | 1290–1292 | 115–116 | 1962–2006 | 205–218 | 77 |
| DLCS (all, test by cross-fitting) | 1613 | 144 | 2487 | 264 | – |
| LUNA25 5% | 106 | – | 281–372 | 12–42 | 268 |
| LUNA25 10% | 212 | – | 574–720 | 36–75 | 190 |
| LUNA25 25% | 530 | – | 1503–1649 | 127–159 | 120 |
| LUNA25 50% | 1060 | – | 3015–3201 | 264–312 | 85 |
| LUNA25 100% | 2120 | – | 6163 | 555 | 60 |
| Held-out NLST | 648 | 347 | 2617 | 745 | – |
| LIDC-protocol subset | 356 | – | 1938 | 66 | – |

DLCS subsets were drawn from the training pool of each fold; ranges are over 15 fold-repeat combinations. LUNA25 ranges are over ten subsets. DLCS, Duke Lung Cancer Screening; NLST, National Lung Screening Trial

**Table 2** Patient-level AUC on DLCS by arm and number of local training patients

| Arm | Patients | AUC (95% CI) | vs scratch | vs zero-shot | vs diameter |
|---|---|---|---|---|---|
| Zero-shot LIDC | 0 | 0.762 (0.719–0.803) | – | – | −0.027 (−0.056 to 0.002) |
| Diameter | 0 | 0.789 (0.746–0.826) | – | +0.027 (−0.002 to 0.056) | – |
| LUNA25 scratch | 0 (2120 LUNA25) | 0.788 (0.744–0.826) | – | +0.026 (−0.001 to 0.052) | −0.001 (−0.024 to 0.021) |
| LUNA25 full fine-tuning | 0 (2120 LUNA25) | 0.778 (0.736–0.820) | – | +0.016 (−0.004 to 0.038) | −0.010 (−0.033 to 0.014) |
| Scratch | 100 | 0.639 (0.604–0.672)^b,c^ | – | −0.124 (−0.166 to −0.082) | −0.150 (−0.193 to −0.107) |
|  | 200 | 0.714 (0.681–0.746)^b,c^ | – | −0.048 (−0.086 to −0.009) | −0.075 (−0.109 to −0.041) |
|  | 400 | 0.753 (0.715–0.787)^c^ | – | −0.009 (−0.044 to 0.026) | −0.036 (−0.068 to −0.003) |
|  | 800 | 0.770 (0.728–0.807) | – | +0.008 (−0.021 to 0.037) | −0.019 (−0.042 to 0.004) |
|  | 1290–1292 | 0.788 (0.747–0.825) | – | +0.026 (−0.00002 to 0.054) | −0.001 (−0.025 to 0.023) |
| Last-block fine-tuning | 100 | 0.737 (0.697–0.772)^a,b,c^ | +0.098 (0.064 to 0.132) | −0.026 (−0.049 to −0.004) | −0.052 (−0.085 to −0.020) |
|  | 200 | 0.770 (0.730–0.804)^a^ | +0.056 (0.026 to 0.085) | +0.007 (−0.011 to 0.027) | −0.019 (−0.046 to 0.006) |
|  | 400 | 0.767 (0.725–0.806) | +0.014 (−0.014 to 0.043) | +0.005 (−0.013 to 0.023) | −0.022 (−0.049 to 0.004) |
|  | 800 | 0.774 (0.732–0.814) | +0.004 (−0.017 to 0.026) | +0.012 (−0.006 to 0.031) | −0.015 (−0.039 to 0.009) |
|  | 1290–1292 | 0.775 (0.731–0.815) | −0.013 (−0.034 to 0.008) | +0.013 (−0.005 to 0.031) | −0.014 (−0.037 to 0.010) |
| Full fine-tuning | 100 | 0.720 (0.681–0.755)^a,b,c^ | +0.081 (0.050 to 0.112) | −0.043 (−0.072 to −0.014) | −0.069 (−0.104 to −0.034) |
|  | 200 | 0.753 (0.716–0.788)^a,c^ | +0.040 (0.012 to 0.067) | −0.009 (−0.034 to 0.016) | −0.035 (−0.064 to −0.006) |
|  | 400 | 0.761 (0.720–0.799)^c^ | +0.009 (−0.016 to 0.034) | −0.001 (−0.022 to 0.023) | −0.027 (−0.055 to −0.001) |
|  | 800 | 0.777 (0.734–0.816) | +0.007 (−0.014 to 0.027) | +0.014 (−0.005 to 0.036) | −0.012 (−0.035 to 0.010) |
|  | 1290–1292 | 0.779 (0.735–0.820) | −0.009 (−0.028 to 0.010) | +0.017 (−0.002 to 0.038) | −0.009 (−0.031 to 0.012) |

Values are the mean AUC of three cross-fitting repeats with patient bootstrap 95% confidence intervals. The zero-shot model is the source model without target training. LUNA25-trained models used all 2120 LUNA25 patients and no DLCS patients. ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

<!--FIGURES-->

**Fig. 1** Study design. A compact three-dimensional CNN pretrained on LIDC-IDRI radiologist ratings was fine-tuned, or a network was trained from scratch, on nested subsets of DLCS patients (primary analysis, five-fold cross-fitting repeated three times) and of LUNA25 patients (secondary analysis, tested on held-out NLST). Models were compared with the unchanged (zero-shot) model and with the annotated nodule diameter

**Fig. 2** Patient-level AUC on DLCS against the number of local training patients, (a) in all patients and in patients whose largest nodule was (b) below 8 mm, (c) 8 to <15 mm, and (d) 15 mm or more. The x-axis is logarithmic. Bars are patient bootstrap 95% confidence intervals. The dotted line and gray band show the zero-shot model and its 95% confidence interval; the dashed line shows diameter alone; the dash-dot line shows full fine-tuning on 2120 LUNA25 patients. Points are slightly offset horizontally for readability

**Fig. 3** Paired differences in patient-level AUC on DLCS with 95% confidence intervals: (a) fine-tuning arms minus scratch, (b) every arm minus the zero-shot model, and (c) every arm minus diameter. The dashed line marks no difference

**Fig. 4** Secondary analysis: mean single-run AUC against the number of LUNA25 training patients on (a) held-out NLST, nodule level, and (b) its LIDC-protocol subset. The x-axis is logarithmic. Bars are two-level bootstrap 95% confidence intervals. The dotted line and gray band show the zero-shot model; the dashed line shows the annotated diameter
