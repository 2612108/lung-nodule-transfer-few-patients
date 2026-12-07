# Fine-tuning a compact pretrained lung nodule model at a new screening site: comparison with the unchanged model and nodule size

Quang-Tuyen Lai^1^ (ORCID 0009-0003-9898-9696), Thanh-Nghia Nguyen^1,*^ (ORCID 0000-0001-7366-2257)

^1^ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

^*^ Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn

**Acknowledgments** The authors thank the teams that built and shared the LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and Duke Lung Cancer Screening datasets.

## Abstract

**Purpose** A screening site building its own nodule malignancy model often has few patients with known outcomes. We asked whether fine-tuning a model pretrained on public radiologist ratings helps, compared with training from scratch, the unchanged model, and nodule size.

**Methods** A compact three-dimensional convolutional network pretrained on LIDC-IDRI ratings was fine-tuned, or a network was trained from scratch, on 100 to about 1290 patients of the Duke Lung Cancer Screening dataset (1613 patients, 144 with cancer), with five-fold cross-fitting repeated three times. Comparators were the unchanged (zero-shot) model and the annotated nodule diameter, whose AUCs were known when this analysis was planned. Post hoc additions were Lung-RADS, a foundation model (FMCIB), an outcome-trained source model, and a shorter schedule.

**Results** With 100 local patients, last-block fine-tuning reached an area under the curve (AUC) of 0.737, against 0.639 from scratch (difference +0.098; 95% CI, 0.064 to 0.132). It did not beat the zero-shot model (0.762). No locally trained CNN exceeded the zero-shot model or diameter (0.789) or added to diameter. Post hoc, Lung-RADS reached 0.809. FMCIB, an outcome-trained source, and a shorter schedule did not change these findings.

**Conclusion** For this compact network, fine-tuning with about 100 local patients beat training from scratch but not the unchanged model, and no network beat nodule size. Sites should compare local models with both before use.

**Keywords** Lung neoplasms · Pulmonary nodule · Transfer learning · Deep learning · Computed tomography · Sample size

## Introduction

Low-dose computed tomography (CT) screening reduces lung cancer mortality [1, 2], but most screen-detected nodules are benign. Nodule size is the main factor in current management rules [3, 4]. Deep learning models estimate nodule malignancy with high discrimination when they are trained on thousands of screening examinations [5–7]. Most hospitals and screening programs cannot assemble such data. Labels need pathology or long follow-up, and expert annotation is costly [8, 9]. A new site may have only a few hundred patients with known outcomes.

When labels are scarce, one remedy is semi-supervised or self-supervised learning [10, 11]. Another is transfer learning, which adapts a model trained on another dataset [12, 13]. Its value depends on the target size, the similarity of source and target tasks, and how much of the network is retrained [14–17]. Full fine-tuning can adapt the source features but may also distort them [18]. For three-dimensional CT, Models Genesis and the FMCIB foundation model have been proposed as starting points [19, 20].

For lung nodules, the evidence is incomplete. Obreja et al. measured how performance grows with the size of the training set, but without transfer [21]. Tushar et al. compared pretrained starting points across screening datasets at a single training size [22]. Others transferred models between populations, again at one size [23, 24]. Pai et al. reported that the FMCIB features helped most when training data were few [20]. Tushar et al. found that frozen foundation-model features gave an external AUC no higher than nodule size alone [25]. Most studies compare fine-tuning only with training from scratch. A site, however, has two simpler options: use a pretrained model unchanged, or rank nodules by size. A local model is useful only if it beats both. In addition, the largest public nodule dataset, LIDC-IDRI, carries radiologist ratings of suspected malignancy rather than confirmed diagnoses [26]. Whether a model trained on such ratings is a useful starting point at a new site has not been measured across training sizes.

We asked three questions. With how many local patients does fine-tuning a rating-pretrained model beat training from scratch? With how many does it beat the unchanged model? Does any model beat nodule size? We answered them with a learning curve on one institution's screening data, under a written protocol.

## Materials and methods

### Study design and protocol history

The study followed a written protocol that fixed the data, training settings, arms, and analyses before any training run (repository commit 98aa337). The original design trained on random patient subsets of LUNA25 and tested on held-out National Lung Screening Trial (NLST) patients. Three amendments followed, each recorded before the runs it affects. Amendment A1 (commit 8da03e2) set the initialization of the new output layer after smoke tests. Amendment A2 (commit f384751) followed the first results. It made the AUC of a single training run the estimand and added the unchanged (zero-shot) model as a comparator. Internal review then found that annotated diameter separated held-out NLST almost perfectly, because its malignant and benign lesions came from different annotation projects. Amendment A3 (commit f66d88f) therefore made a learning curve within the Duke Lung Cancer Screening (DLCS) dataset the primary analysis. A3 was written before any model was trained on DLCS. The AUCs of the zero-shot model, the LUNA25-trained models, and diameter on DLCS were already known at that time. The LUNA25 learning curve is reported as a secondary analysis. Fig. 1 summarizes the design.

### Data

*Source data.* In LIDC-IDRI, up to four radiologists marked nodules of 3 mm or larger on thoracic CT and rated their likelihood of malignancy from 1 to 5 [26]. Nodules were grouped by the mean rating into benign (below 2.5), indeterminate (2.5 to below 3.5), and malignant (3.5 or higher). The source model used 733 patients with 2259 nodules. Patients with a pathology diagnosis record were kept out of source training for a separate analysis.

*Primary target data.* DLCS contains annotated nodules on one screening CT per patient from Duke University Health System [27, 28]. It had 1613 patients with 2487 nodules. A nodule was malignant if the dataset labeled it as cancer (264 nodules), and a patient was positive if any nodule was malignant (144 patients). The patient diameter was the largest annotated in-plane size of any of the patient's nodules.

*Secondary data.* LUNA25 is a public set of nodules from NLST participants [29, 30]: 2120 patients with 6163 nodules, 555 labeled malignant from the NLST outcome. A held-out NLST test set (648 patients, no LUNA25 participants) took malignant lesions from NLST-Sybil and NLSTSeg and benign lesions from LIDC-annot-NLST501 [7, 31–33]; details are in Online Resource 1.

### Preprocessing and network

The same preprocessing was applied to all datasets. Each nodule was cut from the CT volume around its annotated center, resampled to 1-mm isotropic voxels, and padded or cropped to 64 × 64 × 64 mm. Intensities were windowed from −1000 to 400 Hounsfield units (HU) and scaled to [0, 1]. The network received the central 32-mm cube. Training used random flips, 90° rotations, shifts of up to 4 voxels, and small intensity changes.

The network was a compact three-dimensional residual CNN [34] with 0.21 million parameters; compact networks have also been proposed for other medical image tasks [35]. It had a 16-channel input convolution and two residual blocks with 32 and 64 channels, each followed by max pooling. Global average pooling, a 32-unit fully connected layer with dropout of 0.4, and a three-class output followed. Three source models were trained on LIDC-IDRI for 60 epochs with AdamW [36]. Settings were a learning rate of 10^−3^, weight decay of 10^−3^, batch size 32, a cosine schedule with 5 warm-up epochs, and class-weighted cross-entropy. The checkpoint with the best macro F1 score on a LIDC validation split of 110 patients was kept. The source models never saw LUNA25, NLST, or DLCS images.

### Model adaptation

For the binary task, a linear layer mapped the three source outputs (logits *z*~ben~, *z*~ind~, and *z*~mal~) to two classes. Under A1, this layer started at the zero-shot decision of the source model:

$$s_{\mathrm{A1}} = z_{\mathrm{mal}} - \frac{1}{2}\left(z_{\mathrm{ben}} + z_{\mathrm{ind}}\right)$$ (1)

The arms were:

- *Scratch*: random initialization; all layers trained with a learning rate of 10^−3^.
- *Last-block fine-tuning*: LIDC weights; the second residual block (10^−4^) and the fully connected layers (10^−3^) trained.
- *Full fine-tuning*: LIDC weights; all layers trained (10^−4^ for convolutional layers, 10^−3^ for fully connected layers).
- *Head retraining*: LIDC weights; only the fully connected layers trained (10^−3^), with batch-normalization statistics frozen. On DLCS, this arm was added post hoc.

All arms used the same optimizer, augmentation, and batch size as source training. The loss over a batch of *B* nodules was the class-weighted cross-entropy

$$\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} w_{y_i}\log p_{y_i}(x_i), \qquad w_c = \frac{N}{2N_c}$$ (2)

where *p*~c~(*x*) is the softmax probability of class *c*, *N* is the number of training nodules, and *N*~c~ the number in class *c*. Small subsets contain too few cancers for a validation split, so no checkpoint was selected. Each run trained for a fixed number of epochs and used the last epoch. With *n* training patients, the number of epochs was

$$E = \mathrm{round}\left(60\sqrt{2120/n}\right)$$ (3)

so that smaller subsets received more passes over the data; the constant keeps the rule of the LUNA25 analysis (60 epochs for 2120 patients).

### Primary analysis: learning curve within DLCS

DLCS patients were split into five folds, stratified by cancer status. For each held-out fold, the other four folds formed the training pool. The pool was randomly ordered, and the first 100, 200, 400, or 800 patients, or all of them, formed nested training subsets. Scores of the five held-out folds were pooled, so no patient was scored by a model that saw them. The whole procedure was repeated three times with new folds. This gave 225 runs (3 arms × 5 sizes × 5 folds × 3 repeats), plus 315 post hoc runs (head retraining, FMCIB fine-tuning, and Amendment A5). Table 1 gives the subset composition; the number of cancer patients in 100-patient subsets ranged from 3 to 15. 

The score *s*~ij~ of nodule *j* of patient *i* was the softmax probability of the malignant class. The patient score was

$$S_i = \max_j s_{ij}$$ (4)

Comparators used the same patients. The *zero-shot model* applied each of the three source models without target training. Its probability and A1 decision (Eq. 1) gave the same AUC (0.762 for both). *LUNA25-trained models* were the scratch and full fine-tuning models trained on all 2120 LUNA25 patients in the secondary analysis (ten runs each), with no DLCS training. To test whether a model adds to size, the protocol specified a logistic combination of diameter *d*~i~ and model score:

$$\mathrm{logit}\,P_i = \beta_0 + \beta_1\log d_i + \beta_2\,\mathrm{logit}\,S_i$$ (5)

The protocol fitted it on the training pool, where scores are overfitted. As a deviation, we fitted it by a second five-fold cross-validation on the cross-fitted scores. The same was done with Lung-RADS in place of log diameter.

Post hoc additions followed internal review. *Lung-RADS* was the category assigned by the radiologist as recorded in DLCS, used as an ordinal score. Patient counts, with cancers in parentheses, were 1: 8 (0), 2: 902 (24), 3: 277 (14), 4A: 227 (27), 4B: 145 (47), 4X: 54 (32). The *FMCIB probe* was a logistic regression on frozen features of the FMCIB foundation model [20], with the regularization fixed in the protocol (C = 3 × 10^−4^, class-balanced). It was fitted on the same subsets and folds as the CNN arms. Amendment A4 (commit e89680a), written after all other DLCS results, added end-to-end *FMCIB fine-tuning*. The whole network (184 million parameters) was trained on the same subsets and folds, with the output layer initialized from the probe. Learning rates were 10^−5^ for the trunk and 10^−4^ for the output layer, with 10√(2120/*n*) epochs. Amendment A5 (commit d41f318) added full fine-tuning from the three LUNA25-trained models, a schedule with a quarter of the epochs (last-block and full fine-tuning, 100 to 400 patients), and a two-level bootstrap that resampled repeats and then patients.

### Secondary analysis: LUNA25 learning curve

LUNA25 subsets of 106 to 2120 patients (ten random nested subsets per size) were used with the same arms, plus head retraining and an FMCIB feature probe [20], and tested on held-out NLST (Online Resource 1).

### Statistical analysis

The primary endpoint was the patient-level AUC on DLCS. With *n*~1~ cancer patients (set *P*) and *n*~0~ other patients (set *N*),

$$\mathrm{AUC} = \frac{1}{n_1 n_0}\sum_{i\in P}\sum_{k\in N}\left[\mathbb{1}(S_i > S_k) + \frac{1}{2}\,\mathbb{1}(S_i = S_k)\right]$$ (6)

In repeat *r*, each patient was scored by the model of the fold that held it out, giving cross-fitted scores *S*~i~^(r)^. For each arm and size, we report

$$\overline{\mathrm{AUC}} = \frac{1}{3}\sum_{r=1}^{3}\mathrm{AUC}\left(S^{(r)}\right)$$ (7)

and its standard deviation across repeats. Reference models with several checkpoints (zero-shot, LUNA25-trained) were treated the same way: AUCs of single models were averaged, and scores were never averaged. As a sensitivity analysis, AUCs were also computed within each fold and averaged, which removes differences in score scale between fold models.

The 95% confidence interval (CI) came from 2000 bootstrap resamples of patients [37]; p-values used 10,000 resamples. This CI reflects patient sampling, not the variation between training runs. The same resamples were used for all arms, so differences are paired. For arms *A* and *B*, the 95% CI of Δ = AUC~A~ − AUC~B~ was given by the 2.5th and 97.5th percentiles of its bootstrap values Δ~b~. The two-sided p-value was

$$p = 2\min\left\{\Pr(\Delta_b\le 0),\ \Pr(\Delta_b\ge 0)\right\}$$ (8)

The primary family had 35 comparisons: fine-tuning against scratch and against the zero-shot model, and each locally trained arm against diameter, at five sizes. Its p-values were also adjusted with the Holm method (raw and adjusted values in Online Resource 1, Table S6). A difference was called nominally significant if its 95% CI excluded 0. No equivalence margin was set, so CIs that contained 0 were not taken as evidence of equivalence. AUCs were also computed within patient diameter strata (<8, 8 to <15, and ≥15 mm), which A3 fixed. Strata, combinations, and post hoc references were not adjusted.

In the secondary analysis, a two-level bootstrap resampled runs and then patients (Online Resource 1). Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable [38].

### Software and use of AI tools

Analyses used Python 3.12, PyTorch 2.11, and scikit-learn 1.9 on one NVIDIA GeForce RTX 3060 graphics card (12 GB). A DLCS run took 10 to 111 s. Claude (Anthropic), a large language model, was used to help write analysis code and to draft and edit the manuscript. The authors checked all code, numbers, and text and take full responsibility for them.

## Results

### Primary analysis: DLCS

All 225 runs were completed. Table 2 gives the AUCs, and Figs. 2 and 3 show the learning curves and paired differences. The standard deviation across repeats was 0.001 to 0.023. Within-fold AUCs were 0.000 to 0.011 higher than pooled AUCs, with the same pattern.

*Against scratch.* With 100 patients, scratch reached 0.639 (95% CI, 0.604–0.672). Last-block and full fine-tuning reached 0.737 and 0.720, with differences of +0.098 (95% CI, 0.064 to 0.132) and +0.081 (95% CI, 0.050 to 0.112). With 200 patients, the gains were +0.056 and +0.040. All four gains were nominally significant; all but the last remained so after Holm adjustment (Holm-adjusted p = 0.11 for full fine-tuning with 200 patients). From 400 patients onward, fine-tuning and scratch did not differ (−0.013 to +0.014).

*Against the unchanged model.* The zero-shot model reached 0.762 (95% CI, 0.719–0.803) with no local training. With 100 patients, both fine-tuning arms were nominally below it (−0.026 (95% CI, −0.049 to −0.004) for last-block and −0.043 (95% CI, −0.072 to −0.014) for full fine-tuning). Neither difference remained after Holm adjustment (Holm-adjusted p = 0.90 and Holm-adjusted p = 0.14). From 200 patients onward, fine-tuned models did not differ from it (−0.009 to +0.017). Scratch was below it with 100 and 200 patients (unadjusted). Models trained on 2120 LUNA25 patients reached 0.788 (scratch) and 0.778 (full fine-tuning), also not different from the zero-shot model.

*Against clinical references.* Diameter alone reached 0.789 (95% CI, 0.746–0.826). No model exceeded it at any size. Scratch and full fine-tuning with up to 400 patients, and last-block fine-tuning with 100 patients, were nominally below it (Fig. 3c); after Holm adjustment, this held for scratch with 100 and 200 patients and both fine-tuning arms with 100 patients. The best locally trained CNN was scratch with all patients (0.788; difference −0.001 (95% CI, −0.025 to 0.023)). Combined with diameter by Eq. 5, no CNN improved on diameter alone (largest gain 0.010). Lung-RADS reached 0.809 (95% CI, 0.768–0.847), similar to diameter (+0.020 (95% CI, −0.011 to 0.051)) and above the zero-shot model (+0.047 (95% CI, 0.017 to 0.075)). No locally trained model exceeded Lung-RADS (−0.170 to −0.021).

*FMCIB probe (post hoc).* The probe reached 0.716 with 100 patients and up to 0.781 with more, above scratch with 100 patients (+0.078 (95% CI, 0.042 to 0.112)) and 200 patients (+0.055 (95% CI, 0.023 to 0.088)). It did not differ from either fine-tuning arm at any size (−0.020 to +0.019) and did not exceed the zero-shot model, diameter, or Lung-RADS. Unlike the CNNs, it added to diameter when combined by Eq. 5 with 200 and 400 patients (+0.020 (95% CI, 0.002 to 0.038) and +0.022 (95% CI, 0.004 to 0.040)), and similarly to Lung-RADS (+0.015 to +0.016).

*Head retraining (post hoc)* was close to last-block fine-tuning at every size (Table S7).

*FMCIB fine-tuning (post hoc).* Fine-tuning the whole foundation model reached 0.670 with 100 patients, below the zero-shot model (−0.092 (95% CI, −0.132 to −0.050)) and the frozen FMCIB probe (−0.046 (95% CI, −0.072 to −0.020)). With 200 patients (0.709), it was still below both. From 400 patients, it did not differ from the CNN arms or the zero-shot model and reached 0.776 (0.734–0.817) with all patients. It never exceeded diameter or Lung-RADS or added to diameter (Table S8).

*Outcome-trained source and shorter schedule (post hoc, A5).* The three LUNA25-trained models reached 0.777 (0.732–0.818) on DLCS unchanged. Fine-tuning them on 100 DLCS patients lowered this to 0.741 (−0.036 (95% CI, −0.063 to −0.008)). From 200 patients, fine-tuned and unchanged models did not differ (−0.013 to +0.008), and none exceeded diameter or Lung-RADS or added to diameter. With a quarter of the epochs, fine-tuning on 100 patients gained +0.018 (last-block) and +0.025 (full) over the standard schedule and no longer differed from the zero-shot model (−0.018 to −0.007). From 200 patients, schedule differences were −0.002 to +0.014 (Table S9). A two-level bootstrap gave wider CIs. All Holm-significant differences remained, but four nominal ones lost significance (Table S10).

*Strata* (Table S1). Below 8 mm (1151 patients, 42 with cancer), all AUCs were low (0.554 to 0.622; diameter 0.622). From 8 to <15 mm (302 patients, 50 with cancer), most models had higher AUCs than diameter (0.658), but none significantly. At 15 mm or more (160 patients, 52 with cancer), fine-tuning with 800 or more patients exceeded the zero-shot model (+0.064 to +0.089). Within Lung-RADS categories, AUCs were mostly low. In 4B/4X (199 patients, 79 with cancer), scratch, full fine-tuning, and the FMCIB probe trained on all patients exceeded diameter (+0.110 to +0.130; unadjusted; Table S5).

### Secondary analysis: LUNA25 learning curve

On held-out NLST, full fine-tuning beat the zero-shot model from 212 patients, but annotated diameter alone reached 0.978 (95% CI, 0.970–0.985), above every model (Online Resource 1, Section S1).

## Discussion

At a screening site with about 100 patients with known outcomes, fine-tuning a CNN pretrained on public radiologist ratings beat training from scratch. It did not beat the pretrained model used as it was; the point estimates were lower, although not significantly after adjustment. From 400 patients onward, no difference was detected between fine-tuned, scratch, and unchanged models, but CIs allowed differences of up to about 0.05 in either direction. No model, trained locally or on 2120 external patients, beat the annotated nodule diameter or Lung-RADS. A frozen foundation-model probe performed like fine-tuning.

Against scratch, our results agree with prior work: pretraining helps most when target data are scarce [12, 14, 16, 21]. However, scratch with 100 patients is weak, so beating it says little. The more useful reference is the unchanged pretrained model, which needs no local labels. Fine-tuning on 100 patients, of whom between 3 and 15 had cancer, moved the model away from it without improving the AUC. A shorter schedule reduced this loss but gave no gain, and a source trained on confirmed outcomes behaved the same way. With so few cancers, fine-tuning may add noise rather than local knowledge. The larger network behaved the same way: fully fine-tuned FMCIB with 100 to 200 patients fell below the unchanged model and below its own frozen probe.

Diameter is a strong and well-known predictor [3, 4], and the CNN sees nodule size in its input. Our models did not rank patients better than size did. Combined with size, the CNN scores added nothing; the FMCIB probe added about 0.02 AUC (unadjusted). Patients below 8 mm made up most of the cohort, and no approach worked well in them; the overall AUC therefore largely reflects separation between size groups. In Lung-RADS 4B/4X, however, models trained on all patients ranked cancers better than diameter; this unadjusted finding needs confirmation.

The secondary analysis shows how a test set can mislead: on held-out NLST, gains over the zero-shot model coexisted with a diameter AUC of 0.98, a known kind of shift [39, 40]. Transfer studies should report a size reference on the same test set.

For practice, a site should first test an available pretrained model, nodule size, and Lung-RADS on its own data. In our data, local fine-tuning with a few hundred patients did not improve on them.

This study has limitations. First, DLCS comes from one institution with 144 cancer patients. Our CIs cannot exclude differences of up to about 0.05 AUC. Second, A3 was written after the NLST results and the DLCS reference AUCs were known, although before any DLCS training. Third, the training rule was fixed and untuned, and the LIDC source was one small network that saw a 32-mm cube and did not beat diameter even without local training. Only one foundation model was fine-tuned end to end, with one untuned rule; others [19] may behave differently. Fourth, 100-patient subsets held only 3 to 15 cancers. Fifth, diameter came from expert annotation; an automatic diameter would likely be weaker. Sixth, secondary comparisons were not adjusted for multiplicity, and Lung-RADS, FMCIB, the LUNA25 source, and the short schedule were added after review. Seventh, calibration and decision thresholds, which matter for deployment, were not studied.

## Conclusion

With about 100 local patients, fine-tuning a compact CNN pretrained on LIDC-IDRI ratings beat training from scratch. It did not beat the unchanged pretrained model, and no CNN beat the annotated nodule diameter at any training size; in a post hoc, unadjusted analysis, a frozen foundation-model probe added only about 0.02 AUC to diameter. Before a site trains or fine-tunes a nodule model, it should test the unchanged model and nodule size on its own patients.

<!--REFERENCES-->
1. The National Lung Screening Trial Research Team. Reduced Lung-Cancer Mortality with Low-Dose Computed Tomographic Screening. N Engl J Med. 2011;365:395-409. https://doi.org/10.1056/NEJMoa1102873
2. de Koning HJ, van der Aalst CM, de Jong PA, Scholten ET, Nackaerts K, Heuvelmans MA, et al. Reduced Lung-Cancer Mortality with Volume CT Screening in a Randomized Trial. N Engl J Med. 2020;382:503-513. https://doi.org/10.1056/NEJMoa1911793
3. MacMahon H, Naidich DP, Goo JM, Lee KS, Leung ANC, Mayo JR, et al. Guidelines for Management of Incidental Pulmonary Nodules Detected on CT Images: From the Fleischner Society 2017. Radiology. 2017;284:228-243. https://doi.org/10.1148/radiol.2017161659
4. McWilliams A, Tammemagi MC, Mayo JR, Roberts H, Liu G, Soghrati K, et al. Probability of Cancer in Pulmonary Nodules Detected on First Screening CT. N Engl J Med. 2013;369:910-919. https://doi.org/10.1056/NEJMoa1214726
5. Ardila D, Kiraly AP, Bharadwaj S, Choi B, Reicher JJ, Peng L, et al. End-to-end lung cancer screening with three-dimensional deep learning on low-dose chest computed tomography. Nat Med. 2019;25:954-961. https://doi.org/10.1038/s41591-019-0447-x
6. Venkadesh KV, Setio AAA, Schreuder A, Scholten ET, Chung K, Wille MMW, et al. Deep Learning for Malignancy Risk Estimation of Pulmonary Nodules Detected at Low-Dose Screening CT. Radiology. 2021;300:438-447. https://doi.org/10.1148/radiol.2021204433
7. Mikhael PG, Wohlwend J, Yala A, Karstens L, Xiang J, Takigami AK, et al. Sybil: A Validated Deep Learning Model to Predict Future Lung Cancer Risk From a Single Low-Dose Chest Computed Tomography. J Clin Oncol. 2023;41:2191-2200. https://doi.org/10.1200/JCO.22.01345
8. Willemink MJ, Koszek WA, Hardell C, Wu J, Fleischmann D, Harvey H, et al. Preparing Medical Imaging Data for Machine Learning. Radiology. 2020;295:4-15. https://doi.org/10.1148/radiol.2020192224
9. Tan S, Zhang T, Deng Y, Nie Z, Wu X, Yan X, et al. A study for expert-informed active pulmonary nodule segmentation. Biomed Eng Lett. 2025;15:735-748. https://doi.org/10.1007/s13534-025-00474-8
10. Xiao Z, Sun H, Liu F. Semi-supervised CT image segmentation via contrastive learning based on entropy constraints. Biomed Eng Lett. 2024;14:1023-1035. https://doi.org/10.1007/s13534-024-00387-y
11. Choi K. Self-supervised learning for CT image denoising and reconstruction: a review. Biomed Eng Lett. 2024;14:1207-1220. https://doi.org/10.1007/s13534-024-00424-w
12. Tajbakhsh N, Shin JY, Gurudu SR, Hurst RT, Kendall CB, Gotway MB, et al. Convolutional Neural Networks for Medical Image Analysis: Full Training or Fine Tuning? IEEE Trans Med Imaging. 2016;35:1299-1312. https://doi.org/10.1109/TMI.2016.2535302
13. Liu J, Jiao G. Cross-domain additive learning of new knowledge rather than replacement. Biomed Eng Lett. 2024;14:1137-1146. https://doi.org/10.1007/s13534-024-00399-8
14. Raghu M, Zhang C, Kleinberg J, Bengio S. Transfusion: understanding transfer learning for medical imaging. In: Advances in Neural Information Processing Systems 32 (NeurIPS 2019). 2019. p. 3347-57. https://doi.org/10.48550/arXiv.1902.07208
15. Kornblith S, Shlens J, Le QV. Do Better ImageNet Models Transfer Better? In: 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2019. p. 2656-2666. https://doi.org/10.1109/CVPR.2019.00277
16. He K, Girshick R, Dollár P. Rethinking ImageNet Pre-Training. In: 2019 IEEE/CVF International Conference on Computer Vision (ICCV). 2019. p. 4917-4926. https://doi.org/10.1109/ICCV.2019.00502
17. Hosseinzadeh Taher MR, Haghighi F, Gotway MB, Liang J. Large-scale benchmarking and boosting transfer learning for medical image analysis. Med Image Anal. 2025;102:103487. https://doi.org/10.1016/j.media.2025.103487
18. Kumar A, Raghunathan A, Jones R, Ma T, Liang P. Fine-tuning can distort pretrained features and underperform out-of-distribution. In: International Conference on Learning Representations (ICLR 2022). 2022. https://doi.org/10.48550/arXiv.2202.10054
19. Zhou Z, Sodha V, Pang J, Gotway MB, Liang J. Models Genesis. Med Image Anal. 2021;67:101840. https://doi.org/10.1016/j.media.2020.101840
20. Pai S, Bontempi D, Hadzic I, Prudente V, Sokač M, Chaunzwa TL, et al. Foundation model for cancer imaging biomarkers. Nat Mach Intell. 2024;6:354-367. https://doi.org/10.1038/s42256-024-00807-9
21. Obreja B, Bosma J, Venkadesh KV, Saghir Z, Prokop M, Jacobs C. Characterizing the Impact of Training Data on Generalizability: Application in Deep Learning to Estimate Lung Nodule Malignancy Risk. Radiol Artif Intell. 2025;7:e240636. https://doi.org/10.1148/ryai.240636
22. Tushar FI, Wang A, Dahal L, Samei E, Harowicz MR, Kalpathy-Cramer J, et al. Reproducible Benchmarking for Lung Nodule Detection and Malignancy Classification Across Multiple Low-Dose CT Datasets. arXiv [preprint]. 2024. https://doi.org/10.48550/arXiv.2405.04605
23. Chen JR, Hou KY, Wang YC, Lin SP, Mo YH, Peng SC, et al. Enhanced Malignancy Prediction of Small Lung Nodules in Different Populations Using Transfer Learning on Low-Dose Computed Tomography. Diagnostics. 2025;15:1460. https://doi.org/10.3390/diagnostics15121460
24. Veasey BP, Amini AA. Low-Rank Adaptation of Pre-Trained Large Vision Models for Improved Lung Nodule Malignancy Classification. IEEE Open J Eng Med Biol. 2025;6:296-304. https://doi.org/10.1109/ojemb.2025.3530841
25. Tushar FI, Adamo S, Rubin GD. Distilling CT Foundation Models into Editable Concept Bottlenecks for Lung Nodule Malignancy Prediction. arXiv [preprint]. 2026. https://doi.org/10.48550/arXiv.2608.07857
26. Armato SG, McLennan G, Bidaut L, McNitt‐Gray MF, Meyer CR, Reeves AP, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A Completed Reference Database of Lung Nodules on CT Scans. Med Phys. 2011;38:915-931. https://doi.org/10.1118/1.3528204
27. Wang AJ, Tushar FI, Harowicz MR, Tong BC, Lafata KJ, Tailor TD, et al. The Duke Lung Cancer Screening (DLCS) Dataset: A Reference Dataset of Annotated Low-Dose Screening Thoracic CT. Radiol Artif Intell. 2025;7:e240248. https://doi.org/10.1148/ryai.240248
28. Wang A, Tushar FI, Harowicz MR, Lafata KJ, Tailor TD, Lo JY. Duke Lung Cancer Screening Dataset 2024 [dataset]. Zenodo; 2024. https://doi.org/10.5281/zenodo.13799069
29. Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Imaging Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14223624
30. Peeters D, Obreja B, Antonissen N, Jacobs C. The LUNA25 Challenge: Public Training and Development set - Annotation Data [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.14673658
31. Fedorov A, Longabaugh WJR, Pot D, Clunie DA, Pieper SD, Gibbs DL, et al. National Cancer Institute Imaging Data Commons: Toward Transparency, Reproducibility, and Scalability in Imaging Artificial Intelligence. Radiographics. 2023;43:e230180. https://doi.org/10.1148/rg.230180
32. Krishnaswamy D, Clunie DA, Fedorov A. NLSTSeg: Expert lesion segmentations and radiomics features for NLST CT images [dataset]. Zenodo; 2025. https://doi.org/10.5281/zenodo.17362624
33. Renoust B, Baudot P, Voyton CM, Chikbouni D, Foriel T, Haddou Y, et al. LIDC-IDRI-like Multi-Reader annotations of lung nodules on NLST CT scans (LIDC-annot-NLST501) [dataset]. The Cancer Imaging Archive; 2026. https://doi.org/10.7937/Y2DX-E334
34. He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. In: 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016. p. 770-778. https://doi.org/10.1109/CVPR.2016.90
35. D’Souza G, Siddalingaswamy PC, Pandya MA. AlterNet-K: a small and compact model for the detection of glaucoma. Biomed Eng Lett. 2024;14:23-33. https://doi.org/10.1007/s13534-023-00307-6
36. Loshchilov I, Hutter F. Decoupled weight decay regularization. In: International Conference on Learning Representations (ICLR 2019). 2019. https://doi.org/10.48550/arXiv.1711.05101
37. Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman and Hall/CRC; 1994. https://doi.org/10.1201/9780429246593
38. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiol Artif Intell. 2024;6:e240300. https://doi.org/10.1148/ryai.240300
39. Varoquaux G, Cheplygina V. Machine learning for medical imaging: methodological failures and recommendations for the future. NPJ Digit Med. 2022;5:48. https://doi.org/10.1038/s41746-022-00592-y
40. Geirhos R, Jacobsen JH, Michaelis C, Zemel R, Brendel W, Bethge M, et al. Shortcut learning in deep neural networks. Nat Mach Intell. 2020;2:665-673. https://doi.org/10.1038/s42256-020-00257-z
<!--ENDREFS-->

## Statements and Declarations

**Funding** The authors declare that no funds, grants, or other support were received during the preparation of this manuscript.

**Competing interests** The authors have no relevant financial or non-financial interests to disclose.

**Author contributions** Quang-Tuyen Lai: study conception and design, software, data analysis, and first draft of the manuscript. Thanh-Nghia Nguyen: study design, supervision, and critical revision of the manuscript. Both authors read and approved the final manuscript.

**Ethics approval** This study used only publicly available, de-identified data. Ethics approval was not required.

**Consent to participate** Not applicable.

**Consent to publish** Not applicable; no individual patient images are shown.

**Data availability** LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and DLCS are publicly available from the cited repositories. The list of held-out NLST lesions is available in the code repository. DLCS-derived data are not redistributed under the dataset license.

**Code availability** The protocol with its amendments, the training and analysis code, the random seeds that define all folds and subsets, and the source model weights are available at https://github.com/2612108/lung-nodule-transfer-few-patients.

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
| Lung-RADS | 0 | 0.809 (0.768–0.847) | – | +0.047 (0.017 to 0.075) | +0.020 (−0.011 to 0.051) |
| LUNA25 scratch | 0^d^ | 0.788 (0.744–0.826) | – | +0.026 (−0.001 to 0.052) | −0.001 (−0.024 to 0.021) |
| LUNA25 full fine-tuning | 0^d^ | 0.778 (0.736–0.820) | – | +0.016 (−0.004 to 0.038) | −0.010 (−0.033 to 0.014) |
| Scratch | 100 | 0.639 (0.604–0.672)^b,c^ | – | −0.124 (−0.166 to −0.082) | −0.150 (−0.193 to −0.107) |
|  | 200 | 0.714 (0.681–0.746)^b,c^ | – | −0.048 (−0.086 to −0.009) | −0.075 (−0.109 to −0.041) |
|  | 400 | 0.753 (0.715–0.787)^c^ | – | −0.009 (−0.044 to 0.026) | −0.036 (−0.068 to −0.003) |
|  | 800 | 0.770 (0.728–0.807) | – | +0.008 (−0.021 to 0.037) | −0.019 (−0.042 to 0.004) |
|  | 1290–1292 | 0.788 (0.747–0.825) | – | +0.026 (−0.000 to 0.054) | −0.001 (−0.025 to 0.023) |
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
| FMCIB probe^e^ | 100 | 0.716 (0.680–0.751)^a,b,c^ | +0.078 (0.042 to 0.112) | −0.046 (−0.083 to −0.007) | −0.072 (−0.109 to −0.037) |
|  | 200 | 0.769 (0.731–0.806)^a^ | +0.055 (0.023 to 0.088) | +0.007 (−0.030 to 0.046) | −0.020 (−0.056 to 0.017) |
|  | 400 | 0.781 (0.740–0.819) | +0.028 (−0.005 to 0.061) | +0.018 (−0.018 to 0.057) | −0.008 (−0.044 to 0.027) |
|  | 800 | 0.778 (0.734–0.820) | +0.008 (−0.025 to 0.041) | +0.016 (−0.021 to 0.055) | −0.011 (−0.046 to 0.024) |
|  | 1290–1292 | 0.777 (0.733–0.819) | −0.011 (−0.042 to 0.020) | +0.015 (−0.022 to 0.054) | −0.012 (−0.046 to 0.022) |

Values are the mean AUC of three cross-fitting repeats with patient bootstrap 95% confidence intervals (2000 resamples; Table S6 uses 10,000, so bounds can differ in the third decimal). The zero-shot model is the source model without target training. ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0; not adjusted for multiplicity, see text for Holm-adjusted results). ^d^ Trained on 2120 LUNA25 patients, no DLCS patients. ^e^ Post hoc; frozen FMCIB features with a logistic probe on the same subsets and folds. Lung-RADS: radiologist category used as an ordinal score. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

<!--FIGURES-->

**Fig. 1** Study design. A CNN pretrained on LIDC-IDRI ratings was fine-tuned, or a network trained from scratch, on nested subsets of DLCS patients (primary) and LUNA25 patients (secondary, tested on held-out NLST), and compared with the zero-shot model, diameter, and Lung-RADS

**Fig. 2** Patient-level AUC on DLCS against the number of local training patients, (a) in all patients and in patients whose largest nodule was (b) below 8 mm, (c) 8 to <15 mm, and (d) 15 mm or more. Logarithmic x-axis; bars are 95% confidence intervals. The dotted line and shaded band show the zero-shot model and its 95% confidence interval; the dashed line shows diameter alone; the dash-dot line shows full fine-tuning on 2120 LUNA25 patients; in (a), the thick solid line shows Lung-RADS (post hoc).

**Fig. 3** Paired differences in patient-level AUC on DLCS with 95% confidence intervals: (a) fine-tuning arms minus scratch, (b) every arm minus the zero-shot model, and (c) every arm minus diameter. Dashed line, no difference
