# Fine-tuning a compact pretrained lung nodule model at a new screening site: comparison with the unchanged model and nodule size

Quang-Tuyen Lai^1^ (ORCID 0009-0003-9898-9696), Thanh-Nghia Nguyen^1,*^ (ORCID 0000-0001-7366-2257)

^1^ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

^*^ Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn

**Acknowledgments** The authors thank the teams that built and shared the LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and Duke Lung Cancer Screening datasets.

## Abstract

**Purpose** A screening site building its own nodule malignancy model often has few patients with known outcomes. We asked whether fine-tuning a model pretrained on public radiologist ratings helps, compared with training from scratch, the unchanged model, and nodule size.

**Methods** A compact three-dimensional network pretrained on LIDC-IDRI ratings was fine-tuned, or trained from scratch, on 100 to about 1290 Duke Lung Cancer Screening patients ({{nDp}} in all, {{nDm}} with cancer), with cross-fitting repeated three times. Comparators were the unchanged (zero-shot) model and the annotated nodule diameter, whose areas under the curve (AUCs) were known when this analysis was planned. Post hoc additions were Lung-RADS, a foundation model (FMCIB), outcome-trained source models (including the released LUNA25 challenge model), tuned schedules, and ten repeats.

**Results** With 100 local patients, last-block fine-tuning reached an AUC of {{q:cf|last|100}}, against {{q:cf|scratch|100}} from scratch ({{qSc:cf|last|100}}; {{r10a}} over ten repeats). It did not beat the zero-shot model ({{q:zeroshot}}). No primary arm significantly exceeded the zero-shot model or diameter ({{q:size}}) overall, or added to diameter. Post hoc, Lung-RADS reached {{LRs}}. These additions did not change the findings; only a frozen foundation-model probe added to diameter (about +0.02, unadjusted). On a size-confounded external set, fine-tuning beat the zero-shot model.

**Conclusion** In this exploratory analysis of a compact network, fine-tuning with about 100 local patients beat training from scratch but not the unchanged model, and no network beat nodule size. Sites should compare local models with both before use.

**Keywords** Lung neoplasms · Pulmonary nodule · Transfer learning · Deep learning · Computed tomography · Sample size

## Introduction

Low-dose computed tomography (CT) screening reduces lung cancer mortality [{{c:nlst,nelson}}], but most screen-detected nodules are benign. Nodule size is the main factor in current management rules [{{c:fleischner,brock}}]. Deep learning models estimate nodule malignancy with high discrimination when they are trained on thousands of screening examinations [{{c:ardila,venk21,sybil}}]. Most hospitals and screening programs cannot assemble such data. Labels need pathology or follow-up, and annotation is costly [{{c:willemink,bmel_tan}}]. A new site may have only a few hundred patients with known outcomes.

When labels are scarce, remedies include semi-supervised or self-supervised learning [{{c:bmel_xiao,bmel_choi}}] and nodule synthesis [{{c:bmel_chen}}]. Another is transfer learning, which adapts a model trained on another dataset [{{c:tajbakhsh,bmel_liu}}]. Its value depends on the target size, the similarity of source and target tasks, and how much of the network is retrained [{{c:kim22,kornblith,heimagenet,taher}}]. For three-dimensional CT, Models Genesis and the Foundation Model for Cancer Imaging Biomarkers (FMCIB) have been proposed as starting points [{{c:genesis,fmcib}}].

For lung nodules, the evidence is incomplete. Obreja et al. measured how performance grows with the size of the training set, but without transfer [{{c:obreja}}]. Zhou et al. found that self-supervised pretraining beat scratch on lung nodule tasks [{{c:genesis}}]. Others transferred models between populations at one size [{{c:chen25,veasey}}]. Pai et al. reported that the FMCIB features helped most when training data were few [{{c:fmcib}}]. Most studies compare fine-tuning only with training from scratch. A site, however, has two simpler options: use a pretrained model unchanged, or rank nodules by size. A local model is useful only if it beats both. In addition, the largest public nodule dataset, LIDC-IDRI, carries radiologist ratings of suspected malignancy rather than confirmed diagnoses [{{c:lidc}}]. Whether such a model is a useful starting point at a new site has not been measured across training sizes.

We asked three questions. With how many local patients does fine-tuning a rating-pretrained model beat training from scratch? With how many does it beat the unchanged model? Does any model beat nodule size? We used a learning curve on one institution's screening data. Reference AUCs were known when this analysis was planned, so it is exploratory.

## Materials and methods

### Study design and protocol history

The study followed a written protocol that fixed the data, training settings, arms, and analyses before any training run (repository commit 98aa337). The original design trained on LUNA25 subsets and tested on held-out National Lung Screening Trial (NLST) patients. Each amendment was recorded before the runs it affects (Section S3). Internal review found that diameter separated held-out NLST almost perfectly, because its malignant and benign lesions came from different annotation projects. Amendment A3 (commit f66d88f) therefore made a learning curve within the Duke Lung Cancer Screening (DLCS) dataset the primary analysis. A3 was written before any model was trained on DLCS. However, the DLCS AUCs of the unchanged (zero-shot) model, the LUNA25-trained models, and diameter were known. The LUNA25 learning curve is secondary (Fig. 1).

### Data

*Source data.* In LIDC-IDRI, up to four radiologists marked nodules of 3 mm or larger on thoracic CT and rated their likelihood of malignancy from 1 to 5 [{{c:lidc}}]. Nodules were grouped by the mean rating into benign (below 2.5), indeterminate (2.5 to below 3.5), and malignant (3.5 or higher). The source model used 733 patients with 2259 nodules (623 patients for training and 110 for validation). Patients with a pathology record were kept out of source training.

*Primary target data.* DLCS contains annotated nodules on one screening CT per patient from Duke University Health System [{{c:dlcs,dlcsds}}]. It had {{nDp}} patients with {{nDn}} nodules. A nodule was malignant if the dataset labeled it as cancer ({{nDmn}} nodules), and a patient was positive if any nodule was malignant ({{nDm}} patients). Patient diameter was the largest annotated in-plane nodule size.

*Secondary data.* LUNA25 is a public set of nodules from NLST participants [{{c:luna25img,luna25ann}}]: 2120 patients with 6163 nodules, 555 labeled malignant from the NLST outcome. A held-out NLST test set ({{nNp}} patients, no LUNA25 participants) took malignant lesions from NLST-Sybil and NLSTSeg and benign lesions from LIDC-annot-NLST501 [{{c:idc,sybil,nlstseg,lidcnlst}}]; details are in Online Resource 1.

### Preprocessing and network

Each nodule was cut from the CT volume around its annotated center, resampled to 1-mm isotropic voxels, and padded or cropped to 64 × 64 × 64 mm. Intensities were windowed from −1000 to 400 Hounsfield units (HU) and scaled to [0, 1]. The network received the central 32-mm cube (Fig. 2). Training used random flips, 90° rotations, shifts of up to 4 voxels, and small intensity changes.

The network was a compact three-dimensional residual convolutional neural network (CNN; Fig. 3a) [{{c:he16}}] with 0.21 million parameters. It had a 16-channel input convolution and two residual blocks with 32 and 64 channels, each followed by max pooling. Global average pooling, a 32-unit fully connected layer with dropout of 0.4, and a three-class output followed. Three source models were trained on LIDC-IDRI for 60 epochs with the AdamW optimizer. Settings were learning rate 10^−3^, weight decay 10^−3^, batch size 32, a cosine schedule with 5 warm-up epochs, and class-weighted cross-entropy. The checkpoint with the best macro F1 score on a LIDC validation split of 110 patients was kept. The source models never saw LUNA25, NLST, or DLCS images.

### Model adaptation

For the binary task, a linear layer mapped the three source outputs (logits *z*~ben~, *z*~ind~, and *z*~mal~) to two classes. Under A1, this layer started at the zero-shot decision of the source model:

$$s_{\mathrm{A1}} = z_{\mathrm{mal}} - \frac{1}{2}\left(z_{\mathrm{ben}} + z_{\mathrm{ind}}\right)$$ (1)

The arms were (Fig. 3b):

- *Scratch*: random initialization; all layers trained with a learning rate of 10^−3^.
- *Last-block fine-tuning*: LIDC weights; the second residual block (10^−4^) and the fully connected layers (10^−3^) trained.
- *Full fine-tuning*: LIDC weights; all layers trained (10^−4^ for convolutional layers, 10^−3^ for fully connected layers).
- *Head retraining*: LIDC weights; only the fully connected layers trained (10^−3^), with batch-normalization statistics frozen. On DLCS, it was added post hoc and was close to last-block fine-tuning (Table S7).

All arms used the same optimizer, augmentation, and batch size as source training. The loss over a batch of *B* nodules was the class-weighted cross-entropy

$$\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} w_{y_i}\log p_{y_i}(x_i), \qquad w_c = \frac{N}{2N_c}$$ (2)

where *p*~c~(*x*) is the softmax probability of class *c*, *N* is the number of training nodules, and *N*~c~ the number in class *c*. Small subsets contain too few cancers for a validation split, so no checkpoint was selected. Each run trained for a fixed number of epochs and used the last epoch. With *n* training patients, the number of epochs was

$$E = \mathrm{round}\left(60\sqrt{2120/n}\right)$$ (3)

so that smaller subsets received more passes (60 epochs for 2120 patients, as in the LUNA25 analysis).

### Primary analysis: learning curve within DLCS

DLCS patients were split into five folds, stratified by cancer status. For each held-out fold, the other four folds formed the training pool. The pool was randomly ordered, and the first 100, 200, 400, or 800 patients, or all of them, formed nested training subsets (Fig. 3c). Held-out scores were pooled, so no patient was scored by a model that saw them. The procedure was repeated three times with new folds. This gave 225 runs (3 arms × 5 sizes × 5 folds × 3 repeats), plus 435 post hoc runs (head retraining and Amendments A4 to A7) and, in A8, 525 repeat runs and 225 tuned runs. Run *f* of repeat *r* used seed 5*r* + *f* and source model (5*r* + *f*) mod 3. Table 1 gives the subset composition; the number of cancer patients in 100-patient subsets ranged from {{cD100}}. 

The score *s*~ij~ of nodule *j* of patient *i* was the softmax probability of the malignant class. The patient score was

$$S_i = \max_j s_{ij}$$ (4)

Comparators used the same patients. The *zero-shot model* applied each of the three source models without target training. Its probability and A1 decision (Eq. 1) gave the same AUC ({{za1}}). *LUNA25-trained models* were the scratch and full fine-tuning models trained on all 2120 LUNA25 patients in the secondary analysis (ten runs each), with no DLCS training. To test whether a model adds to size, the protocol specified a logistic combination of diameter *d*~i~ and model score:

$$\mathrm{logit}\,P_i = \beta_0 + \beta_1\log d_i + \beta_2\,\mathrm{logit}\,S_i$$ (5)

The protocol fitted it on the training pool, where scores are overfitted. As a deviation, we fitted it by a second five-fold cross-validation on the cross-fitted scores. The same was done with Lung-RADS in place of log diameter.

Post hoc additions were made after the primary results. *Lung-RADS* was the category assigned by the radiologist as recorded in DLCS, used as an ordinal score; it may draw on prior scans that the models did not see. Category counts are in Table S5. The *FMCIB probe* was a logistic regression on frozen features of the FMCIB foundation model [{{c:fmcib}}], with the regularization fixed in the protocol (C = 3 × 10^−4^, class-balanced). It was fitted on the same subsets and folds as the CNN arms. Amendments A4 to A8 followed the primary DLCS results (settings in Online Resource 1, Section S3). A4 added end-to-end *FMCIB fine-tuning* of all 184 million parameters, starting from the probe. A5 added full fine-tuning from the LUNA25-trained models, a quarter-length schedule (extended to scratch by A7), and a two-level bootstrap over repeats and patients. A8 tuned the epoch constant (15, 30, or 60) by three-fold cross-validation inside each training subset, added seven repeats of the primary arms, and measured calibration. Without a new amendment, we also recalibrated the zero-shot model on each training subset by logistic regression and set 90%-specificity thresholds on training patients. A6 added the released baseline of the LUNA25 challenge [{{c:luna25ch}}], an Inflated 3D ConvNet (I3D) [{{c:i3d}}] with 12 million parameters trained on LUNA25 outcomes. It was used unchanged and fully fine-tuned.

### Statistical analysis

The primary endpoint was the patient-level AUC on DLCS. With *n*~1~ cancer patients (set *P*) and *n*~0~ other patients (set *N*),

$$\mathrm{AUC} = \frac{1}{n_1 n_0}\sum_{i\in P}\sum_{k\in N}\left[\mathbb{1}(S_i > S_k) + \frac{1}{2}\,\mathbb{1}(S_i = S_k)\right]$$ (6)

In repeat *r*, each patient was scored by the model of the fold that held it out, giving cross-fitted scores *S*~i~^(r)^. For each arm and size, we report

$$\overline{\mathrm{AUC}} = \frac{1}{3}\sum_{r=1}^{3}\mathrm{AUC}\left(S^{(r)}\right)$$ (7)

and its standard deviation across repeats. For reference models with several checkpoints, AUCs of single models were averaged; scores were never averaged. As a sensitivity analysis, AUCs were also averaged over folds, removing score-scale differences between fold models.

The 95% confidence interval (CI) came from 2000 bootstrap resamples of patients [{{c:efron}}]; p-values used 10,000 resamples. This CI reflects patient sampling, not the variation between training runs. The same resamples were used for all arms, so differences are paired. For arms *A* and *B*, the 95% CI of Δ = AUC~A~ − AUC~B~ was given by the 2.5th and 97.5th percentiles of its bootstrap values Δ~b~. The two-sided p-value was

$$p = \min\left\{1,\ \frac{2\left(1 + \min\{\#(\Delta_b\le 0),\ \#(\Delta_b\ge 0)\}\right)}{B + 1}\right\}$$ (8)

where *B* = 10,000.

The primary family had {{nFam}} comparisons: fine-tuning against scratch and against the zero-shot model, and each locally trained arm against diameter, at five sizes. This family and its Holm adjustment were defined after the primary results (Table S6). Differences whose 95% CI excluded 0 were called nominally significant; with no equivalence margin, CIs containing 0 were not taken as equivalence. AUCs were also computed within patient diameter strata (<8, 8 to <15, and ≥15 mm), which A3 fixed. Strata, combinations, and post hoc references were not adjusted.

In the secondary analysis, a two-level bootstrap resampled runs and then patients (Online Resource 1). Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable [{{c:claim}}].

### Software and use of AI tools

Analyses used Python 3.12, PyTorch 2.11, and scikit-learn 1.9 on one NVIDIA GeForce RTX 3060 graphics card (12 GB). A DLCS run took {{tD}} s. Claude (Anthropic), a large language model, was used to help write analysis code and to draft and edit the manuscript. The authors checked all code, numbers, and text and take full responsibility for them.

## Results

### Primary analysis: DLCS

All 225 runs were completed. Table 2 and Figs. 4 and 5 give the results. The standard deviation across repeats was {{sdR}}. Within-fold AUCs were {{wfR}} higher than pooled AUCs, with the same pattern.

*Against scratch.* With 100 patients, scratch reached {{Q:cf|scratch|100}}. Last-block and full fine-tuning reached {{q:cf|last|100}} and {{q:cf|full|100}} (differences, {{qS:cf|last|100}} and {{qS:cf|full|100}}). With 200 patients, the gains were {{qSs:cf|last|200}} and {{qSs:cf|full|200}}. All four gains were nominally significant; all but the last remained so after Holm adjustment ({{pH:full|200|vs_scratch}} for full fine-tuning with 200 patients). From 400 patients onward, fine-tuning and scratch did not differ ({{rS4}}).

*Against the unchanged model.* The zero-shot model reached {{Q:zeroshot}}. With 100 patients, both fine-tuning arms were nominally below it ({{qZ:cf|last|100}} for last-block and {{qZ:cf|full|100}} for full fine-tuning). Neither difference remained after Holm adjustment ({{pH:last|100|vs_zeroshot}} and {{pH:full|100|vs_zeroshot}}). From 200 patients onward, fine-tuned models did not differ from it ({{rZ2}}). Models trained on 2120 LUNA25 patients ({{q:luna_scratch}} scratch; {{q:luna_full}} full fine-tuning) did not differ from it either.

*Against clinical references.* Diameter alone reached {{Q:size}}, and no model exceeded it. Scratch and full fine-tuning with up to 400 patients, and last-block fine-tuning with 100 patients, were nominally below it (Fig. 5c); after Holm adjustment, this held for scratch with 100 and 200 patients and both fine-tuning arms with 100 patients. Combined with diameter by Eq. 5, no primary arm improved on diameter alone (largest gain {{stCNN}}). Lung-RADS reached {{LR}}, similar to diameter ({{LRvX}}) and above the zero-shot model ({{ZvLR}}). No locally trained model exceeded Lung-RADS ({{rLR}}).

*FMCIB probe (post hoc; Table S8a).* The probe reached {{fm100}} with 100 patients and up to {{fmMax}} with more, above scratch with 100 patients ({{fmS100}}) and 200 patients ({{fmS200}}). It did not differ from either fine-tuning arm at any size ({{rFmFT}}) and did not exceed the zero-shot model, diameter, or Lung-RADS. Unlike the CNNs, it added to diameter when combined by Eq. 5 with 200 and 400 patients ({{stFMa}} and {{stFMb}}), and similarly to Lung-RADS ({{stFML}}).

*Other post hoc models.* Fine-tuning the whole FMCIB model (A4) was below the zero-shot model and the probe with 100 patients ({{ff100}}; {{ffZ100}}) and 200 patients, and matched the CNN arms from 400 ({{ffAll}} with all; Table S8). The released LUNA25 challenge model (A6) reached {{pbU}} unchanged, not different from the zero-shot model or diameter. Fine-tuning lowered it with 100 to 800 patients ({{pbD100}} with 100) to {{pbAll}} with all (Table S12). Neither exceeded diameter or Lung-RADS.

*Outcome-trained source and shorter schedule (post hoc, A5).* The three LUNA25 full fine-tuning models used as sources (one per source model) reached {{lfU}} on DLCS unchanged. Fine-tuning on 100 DLCS patients lowered this to {{lf100}} ({{lfS100}}), still nominally above LIDC full fine-tuning at 100 and 400 patients ({{lfF}}). From 200 patients, fine-tuned and unchanged models did not differ ({{lfR}}), and none exceeded diameter or Lung-RADS. A quarter of the epochs helped fine-tuning on 100 patients ({{shG}}; vs zero-shot, {{shZ}}) but not scratch ({{s7S}}; A7; Table S9).


*Two-level bootstrap (A5).* CIs were wider. All Holm-significant differences remained, but {{tlN}} nominal ones lost significance (Table S10).

*Tuned schedule, ten repeats, and calibration (post hoc, A8).* Inner cross-validation chose *c* = 15 in {{c15}} runs with 100 to 400 patients and *c* = 60 in {{c60}} runs with more. Tuning changed AUCs by {{n8D}}; fine-tuning still beat tuned scratch with 100 and 200 patients ({{n8G}}), and no tuned arm exceeded the zero-shot model or diameter (Table S14). Over ten repeats (run-to-run SD, {{r10sd}}), fine-tuning beat scratch with 100 and 200 patients ({{r10G}}). It was below the zero-shot model with 100 ({{r10Z}}), and {{r10bel}} repeat AUCs were below diameter (Table S15). Calibration slopes were {{cal100}} with 100 patients and {{calAll}} with all. All models overestimated risk (calibration-in-the-large, {{citl}}), owing to class-weighted training. Recalibrating the zero-shot model on 100 training patients gave an intercept of {{rcI}} and a slope of {{rcS}} (unrecalibrated, {{rcU}}). With thresholds set on training patients, held-out specificity was {{spR}}; sensitivity was {{seRZ}} for the zero-shot model, {{seRS}} for diameter, and {{seRL}} for Lung-RADS (Table S16).

*Strata* (Table S1). Below 8 mm ({{st1}}), all AUCs were low ({{lo1}} to {{hi1}}; diameter {{qs1:size}}). From 8 to <15 mm ({{st2}}), most models had higher AUCs than diameter ({{qs2:size}}), but none significantly. At 15 mm or more ({{st3}}), fine-tuning with 800 or more patients exceeded the zero-shot model ({{rZ15}}). In 4B/4X ({{n4B}}), three arms trained on all patients exceeded diameter ({{r4B}}; unadjusted; Table S5); last-block fine-tuning with all patients was below diameter in category 2 ({{lr2}}).

### Secondary analysis: LUNA25 learning curve

The same arms were trained on 106 to 2120 LUNA25 patients and tested on held-out NLST (Online Resource 1, Section S1). Full fine-tuning beat the zero-shot model from 212 patients, but diameter alone reached {{SN}}, above every model.

## Discussion

At a screening site with about 100 patients with known outcomes, fine-tuning a CNN pretrained on public radiologist ratings beat training from scratch. It did not beat the pretrained model used as it was; over ten repeats, it was below it. From 400 patients, no difference was detected among fine-tuned, scratch, and unchanged models, but CIs allowed differences of about 0.05. No model, trained locally or on 2120 external patients, beat the annotated nodule diameter or Lung-RADS.

Against scratch, our results agree with prior work: pretraining helps most when target data are scarce [{{c:tajbakhsh,kim22,heimagenet,obreja}}]. However, scratch with 100 patients is weak, so beating it says little. The more useful reference is the unchanged model, which needs no local labels. Fine-tuning on 100 patients, of whom between 3 and 15 had cancer, moved the model away from it without improving the AUC. Tuned schedules, ten repeats, and sources trained on confirmed outcomes did not change this. With so few cancers, fine-tuning may add noise.

Diameter is a strong and well-known predictor [{{c:fleischner,brock}}], and the CNN sees nodule size in its input. Patient scores correlated more with diameter as training grew (Spearman ρ, scratch {{rhoS}} patients; fine-tuning up to {{rhoF}}; zero-shot {{rhoZ}}), so the models may largely relearn size. Combined with size, the CNN scores added nothing; the FMCIB probe added about 0.02 AUC (unadjusted). Most patients had nodules below 8 mm, where no approach worked well, so overall AUC largely reflects separation between size groups. In Lung-RADS 4B/4X, however, models trained on all patients ranked cancers better than diameter; this unadjusted finding needs confirmation.

The secondary analysis shows how a test set can mislead: on held-out NLST, gains over the zero-shot model coexisted with a diameter AUC of 0.98, a known kind of shift [{{c:varo,geirhos}}]. Transfer studies should report a size reference.

For practice, a site should first test an available pretrained model, nodule size, and Lung-RADS on its own data. In our data, local fine-tuning with a few hundred patients did not improve on them, whereas 100 patients sufficed to recalibrate the unchanged model.

This study has limitations. First, DLCS comes from one institution with {{nDm}} cancer patients, and its labels were used as provided. Second, A3 was written after the NLST results and the DLCS reference AUCs were known, although before any DLCS training. Third, the epoch constant was tuned only post hoc, over three values, and other settings were fixed. The LIDC source was one small network that saw a 32-mm cube, and the larger FMCIB and I3D models were each fine-tuned with one untuned rule. Fourth, diameter came from expert annotation whose blinding to outcome is not reported, and no clinical risk model such as the Brock model [{{c:brock}}] was tested. Fifth, secondary comparisons were not adjusted for multiplicity, and several arms were added post hoc. Sixth, no model was recalibrated, and no decision threshold was validated.

## Conclusion

With about 100 local patients, fine-tuning a compact CNN pretrained on LIDC-IDRI ratings beat training from scratch. It did not beat the unchanged pretrained model. No CNN beat the annotated nodule diameter overall, and comparisons within size strata were inconclusive. Before a site trains or fine-tunes a nodule model, it should test the unchanged model and nodule size on its own patients.

<!--REFERENCES-->

## Statements and Declarations

**Funding** The authors declare that no funds, grants, or other support were received during the preparation of this manuscript.

**Competing interests** The authors have no relevant financial or non-financial interests to disclose.

**Author contributions** Quang-Tuyen Lai: study conception and design, software, data analysis, and first draft of the manuscript. Thanh-Nghia Nguyen: study design, supervision, and critical revision of the manuscript. Both authors read and approved the final manuscript.

**Ethics approval** This study used only publicly available, de-identified data under their data-use terms. Ethics approval was not required.

**Consent to participate** Not applicable.

**Consent to publish** Not applicable; Fig. 2 shows de-identified images from the public LIDC-IDRI dataset.

**Data availability** LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and DLCS are publicly available from the cited repositories. The list of held-out NLST lesions is available in the code repository. DLCS-derived data are not redistributed under the dataset license.

**Code availability** The protocol with its amendments, the training and analysis code, the random seeds that define all folds and subsets, and the source model weights are available at https://github.com/2612108/lung-nodule-transfer-few-patients.

<!--TABLES-->

**Table 1** DLCS training subsets and test set

| Set | Patients | Cancer patients | Nodules | Malignant nodules | Epochs |
|---|---|---|---|---|---|
{{TABLE1D}}
| DLCS (all, test by cross-fitting) | {{nDp}} | {{nDm}} | {{nDn}} | {{nDmn}} | – |

DLCS subsets were drawn from the training pool of each fold; ranges are over 15 fold-repeat combinations. Sets of the secondary analysis are in Table S13. DLCS, Duke Lung Cancer Screening

**Table 2** Patient-level AUC on DLCS by arm and number of local training patients

{{TABLE2}}

Values are the mean AUC of three cross-fitting repeats with patient bootstrap 95% confidence intervals (2000 resamples; Table S6 uses 10,000). The zero-shot model is the source model without target training. ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0; not adjusted for multiplicity, see text for Holm-adjusted results). ^d^ Trained on 2120 LUNA25 patients, no DLCS patients. ^e^ Post hoc (A6); released baseline of the LUNA25 challenge, an I3D network, without DLCS training. Lung-RADS (post hoc): radiologist category used as an ordinal score. AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

<!--FIGURES-->

**Fig. 1** Study design. A CNN pretrained on LIDC-IDRI ratings was fine-tuned, or a network trained from scratch, on nested subsets of DLCS patients (primary) and LUNA25 patients (secondary, tested on held-out NLST), and compared with the zero-shot model, diameter, and Lung-RADS

**Fig. 2** Example LIDC-IDRI nodules by mean radiologist rating (rows) and size (columns). Each panel shows the central axial slice of the 64-mm preprocessed patch; the dashed square marks the 32-mm cube that the network receives

**Fig. 3** (a) The compact three-dimensional CNN (0.21 million parameters; 32-mm input). (b) Network parts trained in each arm: shaded, trained from pretrained weights; hatched, trained from random initialization; light gray, as in the matching standard arm; white, frozen; asterisks, post hoc arms; for FMCIB and the released LUNA25 challenge model (I3D), all layers of their own networks were trained. (c) Cross-fitted learning-curve procedure on DLCS, repeated three times with new folds

**Fig. 4** Patient-level AUC on DLCS against the number of local training patients, (a) in all patients and in patients whose largest nodule was (b) below 8 mm, (c) 8 to <15 mm, and (d) 15 mm or more. Logarithmic x-axis; bars, 95% confidence intervals. Dotted line and band, zero-shot model with 95% confidence interval; dashed, diameter; dash-dot, full fine-tuning on 2120 LUNA25 patients; thick solid in (a), Lung-RADS (post hoc)

**Fig. 5** Paired differences in patient-level AUC on DLCS with 95% confidence intervals: (a) fine-tuning arms minus scratch, (b) every arm minus the zero-shot model, and (c) every arm minus diameter. Dashed line, no difference
