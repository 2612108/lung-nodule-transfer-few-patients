# Fine-tuning a rating-pretrained lung nodule model with few local patients: comparison with training from scratch, the unchanged model, and nodule size

Quang-Tuyen Lai^1^ (ORCID 0009-0003-9898-9696), Thanh-Nghia Nguyen^1,*^ (ORCID 0000-0001-7366-2257)

^1^ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

^*^ Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn

**Acknowledgments** The authors thank the teams that built and shared the LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and Duke Lung Cancer Screening datasets.

## Abstract

**Purpose** A screening site that wants its own nodule malignancy model often has only a few hundred patients with known outcomes. We asked whether such a site gains from fine-tuning a model pretrained on public radiologist ratings. We compared fine-tuning with training from scratch, with the unchanged model, and with nodule size.

**Methods** A three-dimensional convolutional network pretrained on LIDC-IDRI ratings was fine-tuned, or a network was trained from scratch, on 100 to about 1290 patients of the Duke Lung Cancer Screening dataset ({{nDp}} patients, {{nDm}} with cancer). Patient-level area under the curve (AUC) was estimated by five-fold cross-fitting repeated three times. Comparators were the unchanged (zero-shot) model, models trained on 2120 LUNA25 patients, and the annotated nodule diameter. A secondary analysis trained on LUNA25 and tested on held-out National Lung Screening Trial patients.

**Results** With 100 local patients, last-block fine-tuning reached an AUC of {{q:cf|last|100}}, against {{q:cf|scratch|100}} from scratch ({{qSc:cf|last|100}}). It was below the zero-shot model ({{q:zeroshot}}; {{qZc:cf|last|100}}). No locally trained model exceeded the zero-shot model at any size. Diameter alone reached {{q:size}}, and no model or combination exceeded it by more than {{maxX}}. In the secondary analysis, diameter reached {{sN}} and exceeded every model.

**Conclusion** With about 100 local patients, fine-tuning beat training from scratch but not the unchanged pretrained model, and no approach beat nodule size. Local models should be compared with the unchanged model and with size before use.

**Keywords** Lung neoplasms · Pulmonary nodule · Transfer learning · Deep learning · Computed tomography · Sample size

## Introduction

Low-dose computed tomography (CT) screening reduces lung cancer mortality [{{c:nlst,nelson}}], but most screen-detected nodules are benign. Nodule size is the main factor in current management rules [{{c:fleischner,brock}}]. Deep learning models estimate nodule malignancy with high discrimination when they are trained on thousands of screening examinations [{{c:ardila,venk21,sybil}}]. Most hospitals and screening programs cannot assemble such data. Labels need pathology or long follow-up, and expert annotation is costly [{{c:willemink,bmel_tan}}]. A new site may have only a few hundred patients with known outcomes.

When labels are scarce, one remedy is more training data, by synthesis [{{c:bmel_mert,bmel_chen}}] or by semi-supervised and self-supervised learning [{{c:bmel_xiao,bmel_choi}}]. Another is transfer learning, which adapts a model trained on another dataset [{{c:tajbakhsh,bmel_liu}}]. Its value depends on the target size, the similarity of source and target tasks, and how much of the network is retrained [{{c:raghu,kornblith,heimagenet,taher}}]. Retraining only the output layer keeps the source features. Full fine-tuning can adapt them but may also distort them [{{c:kumar}}]. For three-dimensional CT, Models Genesis and the FMCIB foundation model have been proposed as starting points [{{c:genesis,fmcib}}].

For lung nodules, the evidence is incomplete. Obreja et al. measured how performance grows with the size of the training set, but without transfer [{{c:obreja}}]. Tushar et al. compared pretrained starting points across screening datasets at a single training size [{{c:tushar}}]. Other studies transferred models between populations or compared adaptation methods, again at one size [{{c:chen25,veasey}}]. Most studies compare fine-tuning only with training from scratch. A site, however, has two simpler options. It can use a pretrained model as it is, with no local training. It can also rank nodules by size alone. A local model is useful only if it beats both. In addition, the largest public nodule dataset, LIDC-IDRI, carries radiologist ratings of suspected malignancy rather than confirmed diagnoses [{{c:lidc}}]. Whether a model trained on such ratings is a useful starting point at a new site has not been measured across training sizes.

We asked three questions. With how many local patients does fine-tuning a rating-pretrained model beat training from scratch? With how many does it beat the unchanged model? Does any model beat nodule size? We answered them with a learning curve on a screening dataset from one institution, under a written protocol.

## Materials and methods

### Study design and protocol history

The study followed a written protocol that fixed the data, training settings, arms, and analyses before any training run (repository commit 98aa337). The original design trained on random patient subsets of LUNA25 and tested on held-out National Lung Screening Trial (NLST) patients. Three amendments followed, each recorded before the runs it affects. Amendment A1 (commit 8da03e2) set the initialization of the new output layer after smoke tests. Amendment A2 (commit f384751) followed the first results. It made the AUC of a single training run the estimand and added the unchanged (zero-shot) model as a comparator. An internal review of those results then found that the held-out NLST set could be separated almost perfectly by annotated nodule diameter. Its malignant and benign lesions came from different annotation projects. Amendment A3 (commit f66d88f) therefore made a learning curve within the Duke Lung Cancer Screening (DLCS) dataset the primary analysis. A3 was written before any model was trained on DLCS. The AUCs of the zero-shot model, the LUNA25-trained models, and diameter on DLCS were already known at that time. The LUNA25 learning curve is reported as a secondary analysis. Fig. 1 summarizes the design.

### Data

*Source data.* In LIDC-IDRI, up to four radiologists marked nodules of 3 mm or larger on thoracic CT and rated their likelihood of malignancy from 1 to 5 [{{c:lidc}}]. Nodules were grouped by the mean rating into benign (below 2.5), indeterminate (2.5 to below 3.5), and malignant (3.5 or higher). The source model used 733 patients with 2259 nodules. Patients with a pathology diagnosis record were kept out of source training for a separate analysis.

*Primary target data.* DLCS contains annotated nodules on one screening CT per patient from Duke University Health System [{{c:dlcs,dlcsds}}]. It had {{nDp}} patients with {{nDn}} nodules. A nodule was malignant if the dataset labeled it as cancer ({{nDmn}} nodules), and a patient was positive if any nodule was malignant ({{nDm}} patients). The patient diameter was the largest annotated in-plane size of any of the patient's nodules.

*Secondary data.* LUNA25 is a public set of nodules from NLST participants [{{c:luna25img,luna25ann}}]. It contains 2120 patients with 6163 nodules, 555 of them labeled malignant from the NLST outcome. The held-out NLST test set used CT series and three annotation collections from the Imaging Data Commons [{{c:idc,nlstds}}]. Malignant lesions came from NLST-Sybil [{{c:sybil,sybilds}}] and NLSTSeg [{{c:nlstseg}}]. Benign lesions were LIDC-protocol nodules from LIDC-annot-NLST501 [{{c:lidcnlst}}] in participants without lung cancer. LIDC-protocol nodules within 10 mm of a cancer annotation in the same series were also malignant. All LUNA25 participants were removed. The set had {{nNp}} patients with {{nNn}} nodules, {{nNm}} malignant, in {{nNcp}} patients with cancer. Duplicate cancer annotations were merged within a series only. Median diameters were {{szB}} mm for benign nodules and {{szS}} and {{szG}} mm for NLST-Sybil and NLSTSeg cancers. A LIDC-protocol subset ({{nLp}} patients, {{nLn}} nodules, {{nLm}} malignant) contained only nodules marked by the same readers.

### Preprocessing and network

The same preprocessing was applied to all datasets. Each nodule was cut from the CT volume around its annotated center, resampled to 1-mm isotropic voxels, and padded or cropped to 64 × 64 × 64 mm. Intensities were windowed from −1000 to 400 HU and scaled to [0, 1]. The network received the central 32-mm cube. Training used random flips, 90° rotations, shifts of up to 4 voxels, and small intensity changes.

The network was a compact three-dimensional residual CNN [{{c:he16}}] with 0.21 million parameters; compact networks have also been proposed for other medical image tasks [{{c:bmel_alter}}]. It had a 16-channel input convolution and two residual blocks with 32 and 64 channels, each followed by max pooling. Global average pooling, a 32-unit fully connected layer with dropout of 0.4, and a three-class output followed. Three source models were trained on LIDC-IDRI for 60 epochs with AdamW [{{c:loshchilov}}]. Settings were a learning rate of 10^−3^, weight decay of 10^−3^, batch size 32, a cosine schedule with 5 warm-up epochs, and class-weighted cross-entropy. The checkpoint with the best macro F1 score on a LIDC validation split of 110 patients was kept. The source models never saw LUNA25, NLST, or DLCS images.

### Model adaptation

For the binary task, a linear layer mapped the three source outputs to two classes. Under A1, this layer started at the zero-shot decision of the source model: the malignant output minus the mean of the other two outputs. The arms were:

- *Scratch*: random initialization; all layers trained with a learning rate of 10^−3^.
- *Last-block fine-tuning*: LIDC weights; the second residual block (10^−4^) and the fully connected layers (10^−3^) trained.
- *Full fine-tuning*: LIDC weights; all layers trained (10^−4^ for convolutional layers, 10^−3^ for fully connected layers).
- *Head retraining* (secondary analysis only): LIDC weights; only the fully connected layers trained (10^−3^).

All arms used the same optimizer, augmentation, batch size, and class-weighted loss as source training. Small subsets contain too few cancers for a validation split, so no checkpoint was selected. Each run trained for a fixed number of epochs, E = round(60 × √(2120/n)) for n training patients, and the last epoch was used.

### Primary analysis: learning curve within DLCS

DLCS patients were split into five folds, stratified by cancer status. For each held-out fold, the other four folds formed the training pool. The pool was randomly ordered, and the first 100, 200, 400, or 800 patients, or all of them, formed nested training subsets. Each model scored the patients of the held-out fold. The scores of the five held-out folds were pooled, so every patient was scored by a model that never saw them. The whole procedure was repeated three times with new folds. This gave 225 runs (3 arms × 5 sizes × 5 folds × 3 repeats). Table 1 gives the subset composition; the number of cancer patients in 100-patient subsets ranged from {{cD100}}. Run seeds and source checkpoints varied across folds and repeats.

Comparators used the same patients. The *zero-shot model* applied each of the three source models without target training. Its score was the softmax probability of the malignant class, which ranks nodules similarly to, but not exactly like, the A1 decision. *LUNA25-trained models* were the scratch and full fine-tuning models trained on all 2120 LUNA25 patients in the secondary analysis (ten runs each), with no DLCS training. *Diameter* was the patient diameter defined above. To test whether a model adds to size, two combinations were formed for each model. One was a logistic regression on log diameter and the logit of the model score, fitted on the training pool of each fold. The other was the mean of the within-fold ranks of diameter and model score, which needs no fitting.

### Secondary analysis: LUNA25 learning curve

Target fractions were 5%, 10%, 25%, 50%, and 100% of the 2120 LUNA25 patients (106 to 2120 patients). For each of ten subset indices, patients were randomly ordered once, and nested subsets were formed. Run k used subset k, seed k, and source model k mod 3. All arms were tested on held-out NLST at the nodule level and on its LIDC-protocol subset. A sensitivity analysis repeated the transfer arms at 5% and 10% with a random output layer and a sign check on training data. The diameter reference was the annotated diameter.

### Statistical analysis

The primary endpoint was the patient-level AUC on DLCS. The patient score was the maximum nodule score. For each arm and size, we report the mean of the three repeat AUCs. Its 95% confidence interval (CI) came from 2000 bootstrap resamples of patients [{{c:efron}}]. The same resamples were used for all arms, so differences are paired. This CI reflects patient sampling; the spread across repeats is reported separately. Comparisons were each fine-tuning arm against scratch, and every model against the zero-shot model and against diameter. A difference was called significant if its 95% CI excluded 0. CIs that contained 0 were not taken as evidence of equivalence. AUCs were also computed within patient diameter strata (<8, 8 to <15, and ≥15 mm), which A3 fixed. The combinations with diameter were secondary.

In the secondary analysis, the estimand was the mean AUC of ten single runs. A two-level bootstrap with 2000 replicates resampled runs and then patients. Patient-level AUC and diameter strata on held-out NLST used 1000 replicates. No correction for multiplicity was applied. Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable [{{c:claim}}].

### Software and use of AI tools

Analyses used Python 3.12, PyTorch 2.11, and scikit-learn 1.9 on one NVIDIA GeForce RTX 3060 graphics card (12 GB). A DLCS run took {{tD}} s. Claude (Anthropic), a large language model, was used to help write analysis code and to draft and edit the manuscript. The authors checked all code, numbers, and text and take full responsibility for them.

## Results

### Primary analysis: DLCS

All 225 runs were completed. Table 2 gives the AUCs, and Figs. 2 and 3 show the learning curves and paired differences.

*Against scratch.* With 100 patients, scratch reached {{Q:cf|scratch|100}}. Last-block and full fine-tuning reached {{q:cf|last|100}} and {{q:cf|full|100}}, with differences of {{qS:cf|last|100}} and {{qS:cf|full|100}}. With 200 patients, the gains were {{qSs:cf|last|200}} and {{qSs:cf|full|200}}, both significant. From 400 patients onward, fine-tuning and scratch did not differ ({{rS4}}). Repeat AUCs ranged from {{rep:scratch|100}} for scratch and {{rep:last|100}} for last-block fine-tuning with 100 patients.

*Against the unchanged model.* The zero-shot model reached {{Q:zeroshot}} with no local training. With 100 patients, both fine-tuning arms were below it ({{qZ:cf|last|100}} for last-block and {{qZ:cf|full|100}} for full fine-tuning). From 200 patients onward, fine-tuned models did not differ from it ({{rZ2}}). Scratch was below it with 100 and 200 patients. With all patients, scratch reached {{q:cf|scratch|all}}, a difference of {{qZ:cf|scratch|all}}. Models trained on 2120 LUNA25 patients reached {{q:luna_scratch}} (scratch) and {{q:luna_full}} (full fine-tuning), also not different from the zero-shot model.

*Against diameter.* Diameter alone reached {{Q:size}}. No model exceeded it at any size. Models trained on 100 patients, and scratch and full fine-tuning with up to 400 patients, were below it (Fig. 3c). The best locally trained model was scratch with all patients ({{qX:cf|scratch|all}}). Logistic combinations with diameter did not exceed diameter alone ({{rCX}}). Rank averages exceeded it only for scratch with all patients ({{qXr:rank|scratch|all}}).

*Diameter strata* (Online Resource 1, Table S1). Below 8 mm ({{st1}}), all AUCs were low, from {{lo1}} to {{hi1}}; diameter reached {{qs1:size}}. From 8 to <15 mm ({{st2}}), the zero-shot model and models trained on 400 or more patients had higher AUCs than diameter ({{qs2:size}}). An example is {{qs2:cf|full|all}} for full fine-tuning with all patients, but no difference was significant. At 15 mm or more ({{st3}}), fine-tuning with 800 or more patients exceeded the zero-shot model ({{rZ15}}). Only the LUNA25-trained scratch model exceeded diameter in a stratum ({{qXs3:luna_scratch}} at ≥15 mm).

### Secondary analysis: LUNA25 learning curve

All 200 main runs and 60 sensitivity runs were completed (Online Resource 1, Tables S2 to S4; Fig. 4). On held-out NLST, full fine-tuning with 106 patients reached {{n:full_0.05}}, against {{n:scratch_0.05}} from scratch ({{dSs:full_0.05}}) and {{n:zeroshot}} for the zero-shot model ({{dZs:full_0.05}}). Fine-tuning exceeded the zero-shot model from 530 patients ({{rZN}}). The annotated diameter, however, reached {{SN}}, above every model by at least {{minGap}}. At the patient level, diameter reached {{sNp}}. On the LIDC-protocol subset, diameter reached {{sNl}} and the zero-shot model {{l:zeroshot}}; no fine-tuned model exceeded the zero-shot model ({{rZL}}). Thus the held-out NLST set mainly measured how well a model recovers lesion size. Within 10–20-mm nodules, the zero-shot model was better than scratch and fine-tuned models trained on 106 to 530 patients. With a random output layer, {{nbad}} of 20 head and last-block runs with 106 patients had an AUC below 0.75, two of them near-inverted ({{inv}}).

## Discussion

At a screening site with about 100 patients with known outcomes, fine-tuning a CNN pretrained on public radiologist ratings beat training from scratch. It did not beat the pretrained model used as it was, and was in fact slightly worse. With 200 or more patients, fine-tuned, scratch, and unchanged models did not differ. No model, trained locally or on 2120 external patients, beat the annotated nodule diameter.

Against scratch, our results agree with prior work: pretraining helps most when target data are scarce [{{c:tajbakhsh,raghu,heimagenet,obreja}}]. However, scratch with 100 patients is a weak model, so a gain over it says little. The more useful reference is the unchanged pretrained model, which needs no local labels. Fine-tuning on 100 patients, of whom between 3 and 15 had cancer, moved the model away from it and lowered the AUC. With few cancers, fine-tuning seems to add noise rather than local knowledge.

The size result has two sides. Diameter is a strong and well-known predictor [{{c:fleischner,brock}}], and the CNN sees nodule size in its input. A model may therefore learn mainly size, and our models did not rank patients better than size did. Within strata, however, the models held some information beyond size. In nodules of 8 mm or more, their AUCs were higher than those of diameter, and fine-tuning with 800 or more patients improved on the zero-shot model in large nodules. These within-stratum gains were small and uncertain. In nodules below 8 mm, which made up most patients, no approach worked well.

The secondary analysis shows how a test set can mislead. On held-out NLST, models trained on LUNA25 beat the zero-shot model by up to 0.06 AUC from 530 patients. Yet diameter alone reached 0.98 there, because benign and malignant lesions came from different annotation projects and differed in size. On such a test set, a gain mainly shows that a model has learned size and the cues of the cancer annotation projects. Shifts of this kind are a known source of overestimated performance [{{c:varo,geirhos}}]. We therefore suggest that learning-curve and transfer studies report a size reference on the same test set.

Two further points concern method. First, averaging the scores of models trained on different subsets raised the held-out NLST AUC with 106 patients from {{n:full_0.05}} to {{v1:full_0.05}} in our first analysis. Such an ensemble uses more than 106 patients, so single runs over many subsets should be reported. Second, the new output layer needed care: with a random initialization, partly frozen models sometimes converged to near-inverted solutions that a sign check on training data did not detect.

For practice, these results suggest that a site should first test an available pretrained model and nodule size on its own data. With a few hundred patients, local fine-tuning is unlikely to improve on them. If it is tried, at least the last block should be fine-tuned, and the result should be compared with both references on held-out local patients.

This study has limitations. First, DLCS comes from one institution with {{nDm}} cancer patients. Our CIs cannot exclude differences of about 0.02 to 0.03 AUC, and the bootstrap does not include the variation between training runs. Second, A3 was written after the NLST results and the DLCS reference AUCs were known, although before any DLCS training. Third, all arms used one fixed training rule; scratch was not tuned, and we tested one source dataset and one small network. Larger pretrained or foundation models [{{c:genesis,fmcib}}] may behave differently. Fourth, diameter came from the expert annotation. An automatic diameter would likely be weaker, so models may compare better with it in practice. Fifth, there was no correction for multiplicity, and calibration was not studied.

## Conclusion

With about 100 local patients, fine-tuning a model pretrained on LIDC-IDRI ratings beat training from scratch. It did not beat the unchanged pretrained model, and no model beat the annotated nodule diameter at any training size. Before a site trains or fine-tunes a nodule model, it should test the unchanged model and nodule size on its own patients.

<!--REFERENCES-->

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
{{TABLE1D}}
| DLCS (all, test by cross-fitting) | {{nDp}} | {{nDm}} | {{nDn}} | {{nDmn}} | – |
{{TABLE1}}
| Held-out NLST | {{nNp}} | {{nNcp}} | {{nNn}} | {{nNm}} | – |
| LIDC-protocol subset | {{nLp}} | – | {{nLn}} | {{nLm}} | – |

DLCS subsets were drawn from the training pool of each fold; ranges are over 15 fold-repeat combinations. LUNA25 ranges are over ten subsets. DLCS, Duke Lung Cancer Screening; NLST, National Lung Screening Trial

**Table 2** Patient-level AUC on DLCS by arm and number of local training patients

{{TABLE2}}

Values are the mean AUC of three cross-fitting repeats with patient bootstrap 95% confidence intervals. The zero-shot model is the source model without target training. LUNA25-trained models used all 2120 LUNA25 patients and no DLCS patients. ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

<!--FIGURES-->

**Fig. 1** Study design. A compact three-dimensional CNN pretrained on LIDC-IDRI radiologist ratings was fine-tuned, or a network was trained from scratch, on nested subsets of DLCS patients (primary analysis, five-fold cross-fitting repeated three times) and of LUNA25 patients (secondary analysis, tested on held-out NLST). Models were compared with the unchanged (zero-shot) model and with the annotated nodule diameter

**Fig. 2** Patient-level AUC on DLCS against the number of local training patients, (a) in all patients and in patients whose largest nodule was (b) below 8 mm, (c) 8 to <15 mm, and (d) 15 mm or more. The x-axis is logarithmic. Bars are patient bootstrap 95% confidence intervals. The dotted line and gray band show the zero-shot model and its 95% confidence interval; the dashed line shows diameter alone; the dash-dot line shows full fine-tuning on 2120 LUNA25 patients. Points are slightly offset horizontally for readability

**Fig. 3** Paired differences in patient-level AUC on DLCS with 95% confidence intervals: (a) fine-tuning arms minus scratch, (b) every arm minus the zero-shot model, and (c) every arm minus diameter. The dashed line marks no difference

**Fig. 4** Secondary analysis: mean single-run AUC against the number of LUNA25 training patients on (a) held-out NLST, nodule level, and (b) its LIDC-protocol subset. The x-axis is logarithmic. Bars are two-level bootstrap 95% confidence intervals. The dotted line and gray band show the zero-shot model; the dashed line shows the annotated diameter
