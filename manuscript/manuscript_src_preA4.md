# Fine-tuning a pretrained lung nodule model at a new screening site: comparison with the unchanged model and nodule size

Quang-Tuyen Lai^1^ (ORCID 0009-0003-9898-9696), Thanh-Nghia Nguyen^1,*^ (ORCID 0000-0001-7366-2257)

^1^ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

^*^ Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn

**Acknowledgments** The authors thank the teams that built and shared the LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and Duke Lung Cancer Screening datasets.

## Abstract

**Purpose** A screening site that wants its own nodule malignancy model often has only a few hundred patients with known outcomes. We asked whether fine-tuning a model pretrained on public radiologist ratings helps, compared with training from scratch, the unchanged model, and nodule size.

**Methods** A compact three-dimensional convolutional network pretrained on LIDC-IDRI ratings was fine-tuned, or a network was trained from scratch, on 100 to about 1290 patients of the Duke Lung Cancer Screening dataset ({{nDp}} patients, {{nDm}} with cancer), with five-fold cross-fitting repeated three times. Comparators were the unchanged (zero-shot) model and the annotated nodule diameter, whose AUCs here were known when this analysis was planned. Lung-RADS and a frozen or fully fine-tuned foundation model (FMCIB) were added post hoc.

**Results** With 100 local patients, last-block fine-tuning reached an area under the curve (AUC) of {{q:cf|last|100}}, against {{q:cf|scratch|100}} from scratch ({{qSc:cf|last|100}}). It was nominally below the zero-shot model ({{q:zeroshot}}; {{qZc:cf|last|100}}), but not after multiplicity adjustment. No locally trained network exceeded the zero-shot model or diameter ({{q:size}}) at any size, and none added to diameter when combined with it. Post hoc, Lung-RADS reached {{LRs}}; the FMCIB probe performed like fine-tuning but added about 0.02 AUC to diameter with 200 to 400 patients. Fully fine-tuned FMCIB was below the zero-shot model with 100 and 200 patients.

**Conclusion** For this compact network, fine-tuning with about 100 local patients beat training from scratch but not the unchanged model, and no network beat nodule size. Sites should compare local models with both before use.

**Keywords** Lung neoplasms · Pulmonary nodule · Transfer learning · Deep learning · Computed tomography · Sample size

## Introduction

Low-dose computed tomography (CT) screening reduces lung cancer mortality [{{c:nlst,nelson}}], but most screen-detected nodules are benign. Nodule size is the main factor in current management rules [{{c:fleischner,brock}}]. Deep learning models estimate nodule malignancy with high discrimination when they are trained on thousands of screening examinations [{{c:ardila,venk21,sybil}}]. Most hospitals and screening programs cannot assemble such data. Labels need pathology or long follow-up, and expert annotation is costly [{{c:willemink,bmel_tan}}]. A new site may have only a few hundred patients with known outcomes.

When labels are scarce, one remedy is semi-supervised or self-supervised learning [{{c:bmel_xiao,bmel_choi}}]. Another is transfer learning, which adapts a model trained on another dataset [{{c:tajbakhsh,bmel_liu}}]. Its value depends on the target size, the similarity of source and target tasks, and how much of the network is retrained [{{c:raghu,kornblith,heimagenet,taher}}]. Full fine-tuning can adapt the source features but may also distort them [{{c:kumar}}]. For three-dimensional CT, Models Genesis and the FMCIB foundation model have been proposed as starting points [{{c:genesis,fmcib}}].

For lung nodules, the evidence is incomplete. Obreja et al. measured how performance grows with the size of the training set, but without transfer [{{c:obreja}}]. Tushar et al. compared pretrained starting points across screening datasets at a single training size [{{c:tushar}}]. Other studies transferred models between populations or compared adaptation methods, again at one size [{{c:chen25,veasey}}]. Pai et al. reported that the FMCIB features helped most when training data were few [{{c:fmcib}}]. Tushar et al. found that frozen foundation-model features gave an external AUC no higher than nodule size alone [{{c:tushar26}}]. Most studies compare fine-tuning only with training from scratch. A site, however, has two simpler options. It can use a pretrained model as it is, with no local training. It can also rank nodules by size alone. A local model is useful only if it beats both. In addition, the largest public nodule dataset, LIDC-IDRI, carries radiologist ratings of suspected malignancy rather than confirmed diagnoses [{{c:lidc}}]. Whether a model trained on such ratings is a useful starting point at a new site has not been measured across training sizes.

We asked three questions. With how many local patients does fine-tuning a rating-pretrained model beat training from scratch? With how many does it beat the unchanged model? Does any model beat nodule size? We answered them with a learning curve on a screening dataset from one institution, under a written protocol.

## Materials and methods

### Study design and protocol history

The study followed a written protocol that fixed the data, training settings, arms, and analyses before any training run (repository commit 98aa337). The original design trained on random patient subsets of LUNA25 and tested on held-out National Lung Screening Trial (NLST) patients. Three amendments followed, each recorded before the runs it affects. Amendment A1 (commit 8da03e2) set the initialization of the new output layer after smoke tests. Amendment A2 (commit f384751) followed the first results. It made the AUC of a single training run the estimand and added the unchanged (zero-shot) model as a comparator. An internal review of those results then found that the held-out NLST set could be separated almost perfectly by annotated nodule diameter. Its malignant and benign lesions came from different annotation projects. Amendment A3 (commit f66d88f) therefore made a learning curve within the Duke Lung Cancer Screening (DLCS) dataset the primary analysis. A3 was written before any model was trained on DLCS. The AUCs of the zero-shot model, the LUNA25-trained models, and diameter on DLCS were already known at that time. The LUNA25 learning curve is reported as a secondary analysis. Fig. 1 summarizes the design.

### Data

*Source data.* In LIDC-IDRI, up to four radiologists marked nodules of 3 mm or larger on thoracic CT and rated their likelihood of malignancy from 1 to 5 [{{c:lidc}}]. Nodules were grouped by the mean rating into benign (below 2.5), indeterminate (2.5 to below 3.5), and malignant (3.5 or higher). The source model used 733 patients with 2259 nodules. Patients with a pathology diagnosis record were kept out of source training for a separate analysis.

*Primary target data.* DLCS contains annotated nodules on one screening CT per patient from Duke University Health System [{{c:dlcs,dlcsds}}]. It had {{nDp}} patients with {{nDn}} nodules. A nodule was malignant if the dataset labeled it as cancer ({{nDmn}} nodules), and a patient was positive if any nodule was malignant ({{nDm}} patients). The patient diameter was the largest annotated in-plane size of any of the patient's nodules.

*Secondary data.* LUNA25 is a public set of nodules from NLST participants [{{c:luna25img,luna25ann}}]: 2120 patients with 6163 nodules, 555 labeled malignant from the NLST outcome. A held-out NLST test set ({{nNp}} patients, no LUNA25 participants) took malignant lesions from NLST-Sybil and NLSTSeg and benign lesions from LIDC-annot-NLST501 [{{c:idc,sybil,nlstseg,lidcnlst}}]; details are in Online Resource 1.

### Preprocessing and network

The same preprocessing was applied to all datasets. Each nodule was cut from the CT volume around its annotated center, resampled to 1-mm isotropic voxels, and padded or cropped to 64 × 64 × 64 mm. Intensities were windowed from −1000 to 400 Hounsfield units (HU) and scaled to [0, 1]. The network received the central 32-mm cube. Training used random flips, 90° rotations, shifts of up to 4 voxels, and small intensity changes.

The network was a compact three-dimensional residual CNN [{{c:he16}}] with 0.21 million parameters; compact networks have also been proposed for other medical image tasks [{{c:bmel_alter}}]. It had a 16-channel input convolution and two residual blocks with 32 and 64 channels, each followed by max pooling. Global average pooling, a 32-unit fully connected layer with dropout of 0.4, and a three-class output followed. Three source models were trained on LIDC-IDRI for 60 epochs with AdamW [{{c:loshchilov}}]. Settings were a learning rate of 10^−3^, weight decay of 10^−3^, batch size 32, a cosine schedule with 5 warm-up epochs, and class-weighted cross-entropy. The checkpoint with the best macro F1 score on a LIDC validation split of 110 patients was kept. The source models never saw LUNA25, NLST, or DLCS images.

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

DLCS patients were split into five folds, stratified by cancer status. For each held-out fold, the other four folds formed the training pool. The pool was randomly ordered, and the first 100, 200, 400, or 800 patients, or all of them, formed nested training subsets. Each model scored the patients of the held-out fold. The scores of the five held-out folds were pooled, so every patient was scored by a model that never saw them. The whole procedure was repeated three times with new folds. This gave 225 runs (3 arms × 5 sizes × 5 folds × 3 repeats), plus 75 post hoc runs of head retraining. Table 1 gives the subset composition; the number of cancer patients in 100-patient subsets ranged from {{cD100}}. Run seeds and source checkpoints varied across folds and repeats.

The score *s*~ij~ of nodule *j* of patient *i* was the softmax probability of the malignant class. The patient score was

$$S_i = \max_j s_{ij}$$ (4)

Comparators used the same patients. The *zero-shot model* applied each of the three source models without target training. Its score was the softmax probability of the malignant class. This score and the A1 decision (Eq. 1) gave the same AUC ({{za1}}). *LUNA25-trained models* were the scratch and full fine-tuning models trained on all 2120 LUNA25 patients in the secondary analysis (ten runs each), with no DLCS training. *Diameter* was the patient diameter defined above. To test whether a model adds to size, the protocol specified a logistic combination of diameter *d*~i~ and model score:

$$\mathrm{logit}\,P_i = \beta_0 + \beta_1\log d_i + \beta_2\,\mathrm{logit}\,S_i$$ (5)

The protocol fitted it on the training pool, where model scores are overfitted. We therefore fitted it by a second five-fold cross-validation on the cross-fitted scores, so that no score or coefficient came from a patient's own data. The same was done with Lung-RADS in place of log diameter.

Two references were added after an internal review of the draft (post hoc). *Lung-RADS* was the category assigned by the radiologist as recorded in DLCS, used as an ordinal score. Patient counts, with cancers in parentheses, were {{lrCounts}}. The *FMCIB probe* was a logistic regression on frozen features of the FMCIB foundation model [{{c:fmcib}}], with the regularization fixed in the protocol (C = 3 × 10^−4^, class-balanced). It was fitted on the same subsets and folds as the CNN arms. Amendment A4 (commit e89680a), written after all other DLCS results, added end-to-end *FMCIB fine-tuning*. The whole network (184 million parameters) was trained on the same subsets and folds, with the output layer initialized from the probe. Learning rates were 10^−5^ for the trunk and 10^−4^ for the output layer, with 10√(2120/*n*) epochs.

### Secondary analysis: LUNA25 learning curve

LUNA25 subsets of 106 to 2120 patients (ten random nested subsets per size) were used with the same arms, plus head retraining and an FMCIB feature probe [{{c:fmcib}}], and tested on held-out NLST (Online Resource 1).

### Statistical analysis

The primary endpoint was the patient-level AUC on DLCS. With *n*~1~ cancer patients (set *P*) and *n*~0~ other patients (set *N*),

$$\mathrm{AUC} = \frac{1}{n_1 n_0}\sum_{i\in P}\sum_{k\in N}\left[\mathbb{1}(S_i > S_k) + \frac{1}{2}\,\mathbb{1}(S_i = S_k)\right]$$ (6)

In repeat *r*, each patient was scored by the model of the fold that held it out, giving cross-fitted scores *S*~i~^(r)^. For each arm and size, we report

$$\overline{\mathrm{AUC}} = \frac{1}{3}\sum_{r=1}^{3}\mathrm{AUC}\left(S^{(r)}\right)$$ (7)

and its standard deviation across repeats. Reference models with several checkpoints (zero-shot, LUNA25-trained) were treated the same way: AUCs of single models were averaged, and scores were never averaged. As a sensitivity analysis, AUCs were also computed within each fold and averaged, which removes differences in score scale between fold models.

The 95% confidence interval (CI) came from 2000 bootstrap resamples of patients [{{c:efron}}]; p-values used 10,000 resamples. This CI reflects patient sampling, not the variation between training runs. The same resamples were used for all arms, so differences are paired. For arms *A* and *B*, the 95% CI of Δ = AUC~A~ − AUC~B~ was given by the 2.5th and 97.5th percentiles of its bootstrap values Δ~b~. The two-sided p-value was

$$p = 2\min\left\{\Pr(\Delta_b\le 0),\ \Pr(\Delta_b\ge 0)\right\}$$ (8)

The primary family had {{nFam}} comparisons: fine-tuning against scratch and against the zero-shot model, and each locally trained arm against diameter, at five sizes. Its p-values were also adjusted with the Holm method (raw and adjusted values in Online Resource 1, Table S6). A difference was called nominally significant if its 95% CI excluded 0. No equivalence margin was set, so CIs that contained 0 were not taken as evidence of equivalence. AUCs were also computed within patient diameter strata (<8, 8 to <15, and ≥15 mm), which A3 fixed. Strata, combinations, and post hoc references were not adjusted.

In the secondary analysis, a two-level bootstrap resampled runs and then patients (Online Resource 1). Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable [{{c:claim}}].

### Software and use of AI tools

Analyses used Python 3.12, PyTorch 2.11, and scikit-learn 1.9 on one NVIDIA GeForce RTX 3060 graphics card (12 GB). A DLCS run took {{tD}} s. Claude (Anthropic), a large language model, was used to help write analysis code and to draft and edit the manuscript. The authors checked all code, numbers, and text and take full responsibility for them.

## Results

### Primary analysis: DLCS

All 225 runs were completed. Table 2 gives the AUCs, and Figs. 2 and 3 show the learning curves and paired differences. The standard deviation across repeats was {{sdR}}. Within-fold AUCs were {{wfR}} higher than pooled AUCs, with the same pattern.

*Against scratch.* With 100 patients, scratch reached {{Q:cf|scratch|100}}. Last-block and full fine-tuning reached {{q:cf|last|100}} and {{q:cf|full|100}}, with differences of {{qS:cf|last|100}} and {{qS:cf|full|100}}. With 200 patients, the gains were {{qSs:cf|last|200}} and {{qSs:cf|full|200}}. All four gains were nominally significant; all but the last remained so after Holm adjustment ({{pH:full|200|vs_scratch}} for full fine-tuning with 200 patients). From 400 patients onward, fine-tuning and scratch did not differ ({{rS4}}).

*Against the unchanged model.* The zero-shot model reached {{Q:zeroshot}} with no local training. With 100 patients, both fine-tuning arms were nominally below it ({{qZ:cf|last|100}} for last-block and {{qZ:cf|full|100}} for full fine-tuning). Neither difference remained after Holm adjustment ({{pH:last|100|vs_zeroshot}} and {{pH:full|100|vs_zeroshot}}). From 200 patients onward, fine-tuned models did not differ from it ({{rZ2}}). Scratch was below it with 100 and 200 patients (unadjusted). With all patients, scratch reached {{q:cf|scratch|all}}, a difference of {{qZ:cf|scratch|all}}. Models trained on 2120 LUNA25 patients reached {{q:luna_scratch}} (scratch) and {{q:luna_full}} (full fine-tuning), also not different from the zero-shot model.

*Against clinical references.* Diameter alone reached {{Q:size}}. No model exceeded it at any size. Scratch and full fine-tuning with up to 400 patients, and last-block fine-tuning with 100 patients, were nominally below it (Fig. 3c); after Holm adjustment, this held for scratch with 100 and 200 patients and both fine-tuning arms with 100 patients. The best locally trained CNN was scratch with all patients ({{qX:cf|scratch|all}}). Combined with diameter by Eq. 5, no CNN improved on diameter alone (largest gain {{stCNN}}). Lung-RADS reached {{LR}}, similar to diameter ({{LRvX}}) and above the zero-shot model ({{ZvLR}}). No locally trained model exceeded Lung-RADS ({{rLR}}).

*FMCIB probe (post hoc).* The probe reached {{fm100}} with 100 patients and up to {{fmMax}} with more, above scratch with 100 patients ({{fmS100}}). It did not differ from either fine-tuning arm at any size ({{rFmFT}}) and did not exceed the zero-shot model, diameter, or Lung-RADS. Unlike the CNNs, it added to diameter when combined by Eq. 5 with 200 and 400 patients ({{stFMa}} and {{stFMb}}), and similarly to Lung-RADS ({{stFML}}).

*Head retraining (post hoc).* Results were close to last-block fine-tuning (differences {{hdL}}): {{hd100}} with 100 patients ({{hdS}} against scratch; {{hdZ}} against the zero-shot model) and {{hdR}} with more patients. It did not add to diameter (Online Resource 1, Table S7).

*FMCIB fine-tuning (post hoc).* Fine-tuning the whole foundation model reached {{ff100}} with 100 patients. This was below the zero-shot model ({{ffZ100}}), the frozen FMCIB probe ({{ffP100}}), and last-block fine-tuning ({{ffL100}}). With 200 patients ({{ff200}}), it was still below all three. From 400 patients, it did not differ from the CNN arms or the zero-shot model and reached {{ffAll}} with all patients. It never exceeded diameter or Lung-RADS and did not add to diameter (Table S8).

*Strata.* Diameter strata are given in Online Resource 1, Table S1. Below 8 mm ({{st1}}), all AUCs were low, from {{lo1}} to {{hi1}}; diameter reached {{qs1:size}}. From 8 to <15 mm ({{st2}}), all models except scratch with 100 or 200 patients had higher AUCs than diameter ({{qs2:size}}), but no difference from diameter was significant. At 15 mm or more ({{st3}}), fine-tuning with 800 or more patients exceeded the zero-shot model ({{rZ15}}). Among single models, only the LUNA25-trained scratch model exceeded diameter in a stratum ({{qXs3:luna_scratch}} at ≥15 mm). Within Lung-RADS categories, all AUCs were low ({{wLR}}; Table S5).

### Secondary analysis: LUNA25 learning curve

All 200 main runs and 60 sensitivity runs were completed (Online Resource 1, Section S1, Tables S2 to S4, Fig. S1). On held-out NLST, full fine-tuning beat the zero-shot model from 212 patients and both fine-tuning arms from 530 patients. However, annotated diameter alone reached {{SN}}, above every model, because benign and malignant lesions came from different annotation projects and differed in size.

## Discussion

At a screening site with about 100 patients with known outcomes, fine-tuning a CNN pretrained on public radiologist ratings beat training from scratch. It did not beat the pretrained model used as it was; the point estimates were lower, although not significantly after adjustment. From 400 patients onward, no difference was detected between fine-tuned, scratch, and unchanged models, with CIs compatible with differences of about ±0.03. No model, trained locally or on 2120 external patients, beat the annotated nodule diameter or Lung-RADS. A frozen foundation-model probe performed like fine-tuning.

Against scratch, our results agree with prior work: pretraining helps most when target data are scarce [{{c:tajbakhsh,raghu,heimagenet,obreja}}]. However, scratch with 100 patients is a weak model, so a gain over it says little. The more useful reference is the unchanged pretrained model, which needs no local labels. Fine-tuning on 100 patients, of whom between 3 and 15 had cancer, moved the model away from it without improving the AUC. With so few cancers, fine-tuning may add noise rather than local knowledge. The larger network behaved the same way: fully fine-tuned FMCIB with 100 to 200 patients fell below the unchanged model and below its own frozen probe.

Diameter is a strong and well-known predictor [{{c:fleischner,brock}}], and the CNN sees nodule size in its input. Our models did not rank patients better than size did. Combined with size, the CNN scores added nothing, whereas the FMCIB probe added about 0.02 AUC with 200 to 400 patients. Within strata, the CNNs may hold some information beyond size, but the differences from diameter were not significant. Patients below 8 mm made up most of the cohort, so the overall AUC largely reflects separation between size groups. In nodules of 8 to <15 mm, most of their AUCs were higher than that of diameter, and fine-tuning with 800 or more patients improved on the zero-shot model in nodules of 15 mm or more. These within-stratum gains were small, uncertain, and not adjusted for multiplicity. In nodules below 8 mm, which made up most patients, no approach worked well.

The secondary analysis shows how a test set can mislead: on held-out NLST, gains over the zero-shot model coexisted with a diameter AUC of 0.98, a known kind of shift [{{c:varo,geirhos}}]. Transfer studies should therefore report a size reference on the same test set.

For practice, these results suggest that a site should first test an available pretrained model, nodule size, and Lung-RADS on its own data. In our data, local fine-tuning with a few hundred patients did not improve on them. If it is tried, the result should be compared with these references on held-out local patients.

This study has limitations. First, DLCS comes from one institution with {{nDm}} cancer patients. Our CIs cannot exclude differences of about 0.02 to 0.03 AUC, and the bootstrap does not include the variation between training runs. Second, A3 was written after the NLST results and the DLCS reference AUCs were known, although before any DLCS training. Third, all arms used one fixed, untuned training rule, and the CNN source was one small network that was below diameter even without local training. Only one foundation model was fine-tuned end to end, with one untuned rule; others [{{c:genesis}}] may behave differently. Fourth, random subsets of 100 patients held only 3 to 15 cancers, so the smallest sizes mainly reflect the number of cancers. Fifth, diameter came from the expert annotation. An automatic diameter would likely be weaker, so models may compare better with it in practice. Sixth, secondary comparisons were not adjusted for multiplicity, and Lung-RADS and both FMCIB arms were added after review. Seventh, calibration and decision thresholds, which matter for deployment, were not studied.

## Conclusion

With about 100 local patients, fine-tuning a compact CNN pretrained on LIDC-IDRI ratings beat training from scratch. It did not beat the unchanged pretrained model, and no CNN beat the annotated nodule diameter at any training size; in a post hoc, unadjusted analysis, a frozen foundation-model probe added only about 0.02 AUC to diameter. Before a site trains or fine-tunes a nodule model, it should test the unchanged model and nodule size on its own patients.

<!--REFERENCES-->

## Statements and Declarations

**Funding** The authors declare that no funds, grants, or other support were received during the preparation of this manuscript.

**Competing interests** The authors have no relevant financial or non-financial interests to disclose.

**Author contributions** Quang-Tuyen Lai: study conception and design, software, data analysis, and first draft of the manuscript. Thanh-Nghia Nguyen: study design, supervision, and critical revision of the manuscript. Both authors read and approved the final manuscript.

**Ethics approval** This study used only publicly available, de-identified data. Ethics approval was not required.

**Consent to participate** Not applicable (public, de-identified data).

**Consent to publish** Not applicable. No images of individual patients are shown.

**Data availability** LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and DLCS are publicly available from the cited repositories. The list of held-out NLST lesions is available in the code repository. DLCS-derived data are not redistributed under the dataset license.

**Code availability** The protocol with its amendments, the training and analysis code, the random seeds that define all folds and subsets, and the source model weights are available at https://github.com/2612108/lung-nodule-transfer-few-patients.

<!--TABLES-->

**Table 1** Training subsets and test sets

| Set | Patients | Cancer patients | Nodules | Malignant nodules | Epochs |
|---|---|---|---|---|---|
{{TABLE1D}}
| DLCS (all, test by cross-fitting) | {{nDp}} | {{nDm}} | {{nDn}} | {{nDmn}} | – |
{{TABLE1}}
| Held-out NLST | {{nNp}} | {{nNcp}} | {{nNn}} | {{nNm}} | – |
| LIDC-protocol subset | {{nLp}} | – | {{nLn}} | {{nLm}} | – |

DLCS subsets were drawn from the training pool of each fold; ranges are over 15 fold-repeat combinations. LUNA25 ranges are over ten subsets. DLCS, Duke Lung Cancer Screening; NLST, National Lung Screening Trial

**Table 2** Patient-level AUC on DLCS by arm and number of local training patients

{{TABLE2}}

Values are the mean AUC of three cross-fitting repeats with patient bootstrap 95% confidence intervals (2000 resamples; Table S6 uses 10,000, so bounds can differ in the third decimal). The zero-shot model is the source model without target training. ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0; not adjusted for multiplicity, see text for Holm-adjusted results). ^d^ Trained on 2120 LUNA25 patients, no DLCS patients. ^e^ Post hoc; frozen FMCIB features with a logistic probe on the same subsets and folds. Lung-RADS: radiologist category used as an ordinal score. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

<!--FIGURES-->

**Fig. 1** Study design. A compact three-dimensional CNN pretrained on LIDC-IDRI radiologist ratings was fine-tuned, or a network was trained from scratch, on nested subsets of DLCS patients (primary analysis, five-fold cross-fitting repeated three times) and of LUNA25 patients (secondary analysis, tested on held-out NLST). Models were compared with the unchanged (zero-shot) model, the annotated nodule diameter, and Lung-RADS

**Fig. 2** Patient-level AUC on DLCS against the number of local training patients, (a) in all patients and in patients whose largest nodule was (b) below 8 mm, (c) 8 to <15 mm, and (d) 15 mm or more. The x-axis is logarithmic. Bars are patient bootstrap 95% confidence intervals. The dotted line and gray band show the zero-shot model and its 95% confidence interval; the dashed line shows diameter alone; the dash-dot line shows full fine-tuning on 2120 LUNA25 patients. Points are slightly offset horizontally for readability

**Fig. 3** Paired differences in patient-level AUC on DLCS with 95% confidence intervals: (a) fine-tuning arms minus scratch, (b) every arm minus the zero-shot model, and (c) every arm minus diameter. The dashed line marks no difference
