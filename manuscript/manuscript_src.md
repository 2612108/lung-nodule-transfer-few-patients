# Fine-tuning a public lung nodule model with few outcome-labeled patients: comparison with training from scratch and with the unchanged model

Quang-Tuyen Lai^1^ (ORCID 0009-0003-9898-9696), Thanh-Nghia Nguyen^1,*^ (ORCID 0000-0001-7366-2257)

^1^ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

^*^ Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn

**Acknowledgments** The authors thank the teams that built and shared the LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and Duke Lung Cancer Screening datasets.

## Abstract

**Purpose** A screening site that builds its own nodule malignancy model often has only a few hundred patients with confirmed outcomes. We asked whether fine-tuning a public model helps such a site, compared both with training from scratch and with using the public model unchanged.

**Methods** A three-dimensional convolutional network pretrained on LIDC-IDRI radiologist ratings was adapted to random patient subsets of LUNA25 (106 to 2120 patients; ten subsets per size). Head retraining, last-block fine-tuning, and full fine-tuning were compared with training from scratch and with the unchanged (zero-shot) model. The primary test set was {{nNp}} National Lung Screening Trial (NLST) patients not in LUNA25. The external set was the Duke Lung Cancer Screening dataset ({{nDp}} patients).

**Results** With 106 patients, full fine-tuning reached a mean single-run area under the curve (AUC) of {{n:full_0.05}} on held-out NLST, against {{n:scratch_0.05}} from scratch ({{dSs:full_0.05}}) and {{n:zeroshot}} for the zero-shot model ({{dZs:full_0.05}}). Fine-tuning exceeded the zero-shot model on held-out NLST from 212 to 530 patients onward ({{rZN}} with 530 or more). It did not exceed it on the external set at any size ({{rZD}}), or on NLST nodules marked by one reader group.

**Conclusion** With about 100 outcome-labeled patients, fine-tuning beat training from scratch but not the unchanged public model. Sites should test the public model before fine-tuning it.

**Keywords** Lung neoplasms · Pulmonary nodule · Transfer learning · Deep learning · Computed tomography · Sample size

## Introduction

Low-dose computed tomography (CT) screening reduces lung cancer mortality [{{c:nlst,nelson}}], but most screen-detected nodules are benign. Deciding which nodules need work-up remains difficult [{{c:fleischner}}]. Deep learning models estimate nodule malignancy with high discrimination when they are trained on thousands of screening examinations [{{c:ardila,venk21,sybil}}]. Most hospitals and screening programs cannot assemble such data. Labels need pathology or long follow-up, and expert annotation is costly [{{c:willemink,bmel_tan}}]. A new site may have only a few hundred patients with confirmed outcomes.

Two remedies are common when labels are scarce. One is to create more training data, for example by synthesis [{{c:bmel_mert,bmel_chen}}] or by semi-supervised and self-supervised learning [{{c:bmel_xiao,bmel_choi}}]. The other is transfer learning: start from a model trained on another dataset and adapt it to the target data [{{c:tajbakhsh,shin,bmel_liu}}]. For medical images, its value depends on the target size, the similarity of source and target tasks, and how much of the network is retrained [{{c:raghu,kornblith,heimagenet,taher}}]. Retraining only the output layer keeps the source features. Full fine-tuning can adapt them but may also distort them [{{c:kumar}}]. For three-dimensional CT, pretrained models such as Models Genesis, Med3D, and the FMCIB foundation model have been proposed as starting points [{{c:genesis,med3d,fmcib}}].

For lung nodules, the evidence is incomplete. Obreja et al. measured how performance grows with the size of the training set, but without transfer [{{c:obreja}}]. Tushar et al. compared several pretrained starting points across screening datasets at a single training size [{{c:tushar}}]. Other studies transferred models between populations or compared adaptation methods, again at one training size [{{c:chen25,veasey}}]. Most such studies compare fine-tuning with training from scratch. A site, however, has a third option: to use a public model as it is, with no local training. If the public model already performs well, the useful question is whether local fine-tuning improves on it, not whether it improves on a weak model trained from scratch. In addition, the largest public nodule dataset with expert labels, LIDC-IDRI, carries radiologist ratings of suspected malignancy rather than confirmed diagnoses [{{c:lidc}}]. How a model trained on such ratings compares with outcome-trained models has not been measured across target sizes.

We therefore asked three questions. First, with how many outcome-labeled patients does fine-tuning a rating-trained public model beat training from scratch? Second, with how many does it beat the unchanged public model? Third, which part of the network should be retrained? We answered them with a prespecified learning-curve study on public screening data, with a held-out test set and an external test set.

## Materials and methods

### Study design and protocol history

The study followed a written protocol that fixed the data, training settings, arms, and analyses before any training run (repository commit 98aa337). Two amendments followed, both recorded before the runs they affect. Amendment A1 (commit 8da03e2) set the initialization of the new output layer after smoke tests (see Model adaptation). Amendment A2 (commit f384751) was made after the first three runs per size had been analyzed and reviewed. The first analysis averaged the scores of three models trained on three different patient subsets. Such a score corresponds to no model that a single site could build. A2 therefore made the AUC of a single training run the primary estimand and added seven new subsets per size (ten in total). It also made the zero-shot model a co-primary comparator and added two sensitivity analyses. The first analysis is reported as a secondary result. The design is summarized in Fig. 1. No test data were used for training or model selection.

### Data

*Source data.* In LIDC-IDRI, up to four radiologists marked nodules of 3 mm or larger on thoracic CT and rated their likelihood of malignancy from 1 to 5 [{{c:lidc}}]. Nodules were grouped by the mean rating into benign (below 2.5), indeterminate (2.5 to below 3.5), and malignant (3.5 or higher). The source model used 733 patients with 2259 nodules. Patients with a pathology diagnosis record were kept out of source training.

*Target data.* LUNA25 is a public development set of nodules from NLST participants [{{c:luna25img,luna25ann}}]. It contains 2120 patients with 6163 annotated nodules, of which 555 are labeled malignant from the NLST cancer outcome. LUNA25 served only as the target training pool.

*Held-out NLST test set (primary).* CT series and three independent expert annotation collections were obtained from the National Cancer Institute Imaging Data Commons [{{c:idc,nlstds}}]. These were NLST-Sybil bounding boxes of screen-detected cancers [{{c:sybil,sybilds}}], NLSTSeg lesion segmentations [{{c:nlstseg}}], and LIDC-annot-NLST501, in which four radiologists per scan marked nodules with the LIDC protocol [{{c:lidcnlst}}]. A lesion was malignant if it matched a cancer annotated on the examination of the diagnosis year. It was benign if it was a LIDC-protocol nodule in a participant without a lung cancer diagnosis during the trial. Lesions without a clear reference standard were excluded, and all LUNA25 participants were removed. The test set had {{nNp}} patients with {{nNn}} nodules, {{nNm}} of them malignant. These patients come from the same trial as LUNA25, so we call the set held-out rather than external.

*LIDC-protocol subset.* Most malignant lesions in the held-out set came from the cancer annotation projects, whereas all benign lesions were LIDC-protocol nodules. A model could therefore exploit differences between annotation projects, for example in how lesion centers were placed. A prespecified sensitivity analysis used only LIDC-annot-NLST501 nodules ({{nLn}} nodules in {{nLp}} patients, {{nLm}} malignant), where benign and malignant nodules were marked by the same readers.

*External test set.* The Duke Lung Cancer Screening (DLCS) dataset contains annotated nodules on one screening CT per patient from a different institution, period, and scanner fleet [{{c:dlcs,dlcsds}}]. It had {{nDp}} patients, {{nDm}} with lung cancer. DLCS gives the cancer label per patient, so the patient score was the maximum nodule score.

### Preprocessing

The same preprocessing was applied to all datasets. Each nodule was cut from the CT volume around its annotated center, resampled to 1-mm isotropic voxels, and padded or cropped to 64 × 64 × 64 mm. Intensities were windowed from −1000 to 400 HU and scaled to [0, 1]. The network received the central 32-mm cube. Training used random flips, 90° rotations, shifts of up to 4 voxels, and small intensity changes.

### Network and source training

The network was a compact three-dimensional residual CNN [{{c:he16}}] with 0.21 million parameters. It had a 16-channel input convolution and two residual blocks with 32 and 64 channels, each followed by max pooling. Global average pooling, a 32-unit fully connected layer with dropout of 0.4, and a three-class output for the LIDC groups followed. Three source models were trained on LIDC-IDRI for 60 epochs with AdamW [{{c:loshchilov}}]. Settings were a learning rate of 10^−3^, weight decay of 10^−3^, batch size 32, a cosine schedule with 5 warm-up epochs, and class-weighted cross-entropy. The checkpoint with the best macro F1 score on a LIDC validation split of 110 patients was kept. The source models never saw LUNA25, NLST, or DLCS images.

### Model adaptation

For the binary target task, a linear layer mapped the three source outputs to two classes (benign, malignant). Four arms were trained on each target subset:

- *Scratch*: random initialization; all layers trained with a learning rate of 10^−3^.
- *Head retraining*: LIDC weights; convolutional layers frozen, including batch-normalization statistics; fully connected layers trained (10^−3^).
- *Last-block fine-tuning*: LIDC weights; the second residual block (10^−4^) and the fully connected layers (10^−3^) trained.
- *Full fine-tuning*: LIDC weights; all layers trained (10^−4^ for convolutional layers, 10^−3^ for fully connected layers).

All arms used the same optimizer, augmentation, batch size, and class-weighted loss as the source training. Small subsets contain too few cancers for a stable validation split, so no checkpoint was selected. Each run trained for a fixed number of epochs, E = round(60/√f) for target fraction f, and the last epoch was used. This gave 268, 190, 120, 85, and 60 epochs for 5%, 10%, 25%, 50%, and 100%.

Under Amendment A1, the binary layer of the transfer arms started at the zero-shot decision of the source model. This decision was the malignant output minus the mean of the benign and indeterminate outputs. The scratch arm kept a random layer. A1 was prompted by a smoke test on a 5% subset, in which a randomly initialized layer gave an inverted solution. That smoke test was scored on held-out NLST (AUC 0.36). To check whether A1 depended on this use of test data, A2 added three sensitivity arms. They repeated the transfer arms with a random binary layer and flipped the score sign only if the AUC on the run's own training patients was below 0.5. These arms were run at 5% and 10%.

### Target subsets

Target fractions were 5%, 10%, 25%, 50%, and 100% of the 2120 LUNA25 patients (106, 212, 530, 1060, and 2120 patients). For each subset index k = 0 to 9, patients were randomly ordered once, and each subset contained the first patients of that order. Smaller subsets were therefore nested within larger ones. All nodules of the selected patients were used. Run k used subset k, random seed k, and source model k mod 3. At 100%, all subsets are identical and k varies only the initialization. The 5% subsets contained {{c5}} cancers (Table 1).

### Reference models

The *zero-shot LIDC model* applied source model k mod 3 without any target training; its score was the softmax probability of the malignant class. The *size-only model* was a logistic regression on the log of the automatic nodule diameter. The diameter was measured in the same way in every dataset (largest sphere inside the −400 HU mask within 5 mm of the nodule center). Because the AUC of a monotone function of size does not depend on the fitted slope, this model has the same AUC at every training size. The *FMCIB probe* was a logistic regression (regularization C = 3 × 10^−4^, class-balanced, fixed in advance) on frozen features of the FMCIB foundation model [{{c:fmcib}}]. It was fitted on the same subsets.

### Statistical analysis

The primary endpoint was the nodule-level area under the receiver operating characteristic curve (AUC) on held-out NLST. For each arm and size, we report the mean AUC of the ten single runs. Its 95% confidence interval (CI) came from a two-level bootstrap with 2000 replicates [{{c:efron}}]. Each replicate resampled the ten runs and then the test patients, keeping all nodules of a patient together. Differences between arms were paired by subset index k and by the same patient resample. The two primary comparisons were each transfer arm against scratch and against the zero-shot model at the same size. "Transfer is worthwhile" required a gain over both. A prespecified equivalence criterion asked whether the lower 95% bound of an arm's AUC exceeded the AUC of scratch with all data minus 0.02. CIs of differences that contained 0 were not taken as evidence of equivalence. DLCS AUCs were computed at the patient level. The LIDC-protocol subset and the sensitivity arms were prespecified sensitivity analyses. All DLCS comparisons and comparisons with the FMCIB probe and size were exploratory, without correction for multiplicity. Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable [{{c:claim}}].

### Software and use of AI tools

Analyses used Python 3.12, PyTorch 2.11, and scikit-learn 1.9 on one NVIDIA GeForce RTX 3060 graphics card (12 GB). Training took 19 to 268 s per run. Claude (Anthropic), a large language model, was used to help write analysis code and to draft and edit the manuscript. The authors checked all code, numbers, and text and take full responsibility for them.

## Results

### Data

The target subsets and test sets are summarized in Table 1. All 200 planned main runs and 60 sensitivity runs were completed. Table 2 gives the AUCs of all arms, and Fig. 2 shows the learning curves.

### Held-out NLST: transfer against scratch

With 106 patients, scratch reached a mean single-run AUC of {{N:scratch_0.05}}. Head retraining reached {{n:head_0.05}}, last-block fine-tuning {{n:last_0.05}}, and full fine-tuning {{n:full_0.05}}. The paired differences from scratch were {{dS:head_0.05}}, {{dS:last_0.05}}, and {{dS:full_0.05}} (Fig. 3a). With 212 patients, the gains were {{dSs:last_0.1}} for last-block and {{dSs:full_0.1}} for full fine-tuning. From 530 patients onward, last-block and full fine-tuning were within 0.01 of scratch ({{rSLF}}), and head retraining was worse than scratch ({{dSs:head_1.0}} with all patients).

Transfer also reduced run-to-run variation (Fig. 4). With 106 patients, single-run AUCs ranged from {{runs:scratch_0.05}} from scratch (SD {{sd:scratch_0.05}}) and from {{runs:full_0.05}} after full fine-tuning (SD {{sd:full_0.05}}).

### Held-out NLST: transfer against the unchanged model

The zero-shot LIDC model reached {{N:zeroshot}} with no target training. With 106 patients, no fine-tuned arm was better than it (Fig. 3b): the differences were {{dZ:last_0.05}} for last-block and {{dZ:full_0.05}} for full fine-tuning. With 212 patients, full fine-tuning was marginally better ({{dZ:full_0.1}}), and last-block fine-tuning was not ({{dZ:last_0.1}}). From 530 patients onward, last-block and full fine-tuning were better than the zero-shot model ({{rZN}}). Scratch also exceeded it from 530 patients ({{dZs:scratch_0.25}}). Thus, by the prespecified rule, transfer was worthwhile on held-out NLST from 212 patients for full fine-tuning only, and from 530 patients for both fine-tuning arms.

### Equivalence criterion

The equivalence threshold was {{thr}} (scratch with all data, {{n:scratch_1.0}}, minus 0.02). No arm met it with fewer than 2120 patients. The highest lower bounds were {{lo:full_0.5}} for full fine-tuning and {{lo:scratch_0.5}} for scratch with 1060 patients. Even full fine-tuning with all patients did not meet it ({{lo:full_1.0}}). The data therefore do not support a claim about the number of patients saved by transfer.

### Sensitivity analyses

On the LIDC-protocol subset, the zero-shot model reached {{L:zeroshot}} (Table 2; Fig. 2b). No fine-tuned arm was better than it at any size ({{rZL}}). With 106 patients, full fine-tuning was worse ({{dZL:full_0.05}}), and scratch was worse still ({{dZLs:scratch_0.05}}). With all patients, scratch reached {{l:scratch_1.0}} ({{dZLs:scratch_1.0}} against the zero-shot model).

With a random binary layer (Table 3; Fig. 4), full fine-tuning was still better than scratch with 106 patients ({{dS:fullR_0.05}}). Head retraining and last-block fine-tuning, however, gave {{nbad}} of 20 runs with an AUC below 0.75 at this size, including two near-inverted runs ({{inv}}). The sign check on training data caught {{nflip}} run, at 212 patients. Thus, A1 mattered for the partly frozen arms, and inverted solutions could not be detected reliably from training data.

### External DLCS (exploratory)

On DLCS, all models reached lower AUCs than on held-out NLST (Fig. 2c). The zero-shot model reached {{D:zeroshot}}. Scratch with 106 patients was worse than it ({{dZD:scratch_0.05}}). No fine-tuned arm was better than the zero-shot model at any size ({{rZD}}; Fig. 3c). Scratch with all patients reached {{D:scratch_1.0}} ({{dZD:scratch_1.0}}). The FMCIB probe reached {{d:fmcib_0.05}} to {{d:fmcib_1.0}}, and size alone {{d:size_1.0}}.

### Other reference models and the first analysis

On held-out NLST, the FMCIB probe reached {{n:fmcib_0.05}} to {{n:fmcib_1.0}}, below fine-tuning at every size, and size alone {{N:size_1.0}}. In the first analysis (scores averaged over three subsets), full fine-tuning with 106 patients reached {{v1:full_0.05}}, against {{v1:scratch_0.05}} from scratch.

## Discussion

Starting from a small CNN pretrained on public radiologist ratings helped a site with few outcome-labeled patients only relative to training from scratch. With 106 patients, fine-tuning raised the mean single-run AUC by about 0.07 and made runs far more stable. It did not, however, improve on the pretrained model used as it was. On the held-out NLST set, local fine-tuning added discrimination from about 212 to 530 patients onward. On nodules marked by one reader group and on an external dataset, it did not add discrimination at any size we tested.

Most transfer-learning studies compare fine-tuning only with training from scratch [{{c:tajbakhsh,raghu,heimagenet}}]. Against that baseline, our results agree with prior work: pretraining helps most when target data are scarce, and its benefit fades as the target set grows. Obreja et al. found a similar flattening of the learning curve for NLST nodules without transfer [{{c:obreja}}]. Our results show that the comparison with scratch can mislead a small site. Scratch with 106 patients was a weak model, so a large gain over it says little. The unchanged public model was the stronger and cheaper option, and it needed no local labels at all.

The three test sets disagreed on the value of target training, and the disagreement is informative. On the full held-out NLST set, models trained on LUNA25 outcomes, including scratch, beat the zero-shot model by up to 0.06 AUC. On the LIDC-protocol subset and on DLCS, the gain was near zero. LUNA25 and the held-out malignant lesions both come from NLST cancer annotations, while the benign lesions come from the LIDC-protocol project. Part of the gain on the full held-out set may therefore reflect cues shared by the cancer annotation projects rather than better malignancy features. The LIDC-protocol subset removes this cue but favors the source model, whose labels came from the same protocol. DLCS, which shares neither, is the fairest test. There, the unchanged model was as good as any fine-tuned model. Such shifts between datasets are a known source of overestimated performance [{{c:varo,geirhos}}].

The choice of what to retrain mattered. Head retraining fell behind scratch once 530 or more patients were available. Features learned from radiologist ratings are therefore useful but not sufficient for outcome labels when many outcome labels exist. Last-block and full fine-tuning gave similar results, in line with transfer benchmarks in which fine-tuning outperformed fixed features [{{c:kornblith,taher}}]. The new output layer also needed care. With a random initialization, partly frozen models sometimes converged to near-inverted solutions with 106 patients. A sign check on the training data did not reveal them. Initializing the new layer at the source decision avoided this failure. Others reusing rating-trained models may meet the same problem.

Our first analysis shows a reporting pitfall. Averaging the scores of models trained on different subsets raised the AUC with 106 patients from {{n:full_0.05}} to {{v1:full_0.05}}. Such an ensemble uses more than 106 patients, so learning-curve studies should report single runs over many subsets.

The frozen foundation-model probe was weaker than fine-tuning on held-out NLST and close to the other models on DLCS. Size alone reached about 0.72 on both test sets, so all learned models carried information beyond size.

For practice, a site should first evaluate an available public model on its own data. With more than a few hundred outcome-labeled patients, fine-tuning at least the last block may then be tried. Any gain should be confirmed on data that do not share annotation sources with the training data.

This study has limitations. First, the held-out NLST set comes from the same trial as LUNA25 and has the annotation-source imbalance described above. We addressed this with the LIDC-protocol subset and with DLCS, but each has its own bias. Second, the LIDC-protocol subset had only {{nLm}} malignant nodules, and DLCS only {{nDm}} patients with cancer, so differences of about 0.02 cannot be excluded. Third, the training length was fixed by a rule rather than tuned. This is realistic for small sites but may favor some arms. Fourth, we tested one source dataset and one small network. Larger networks, fine-tuned foundation models such as Models Genesis or FMCIB [{{c:genesis,fmcib}}], or other sources may behave differently. Fifth, Amendment A1 was prompted by a smoke test scored on test data, and A2 was made after the first results were seen. Both amendments were recorded before the runs they affect, and all results under the first analysis are reported. Sixth, calibration and clinical decision thresholds were not studied.

## Conclusion

For a screening site with about 100 outcome-labeled patients, fine-tuning a public model pretrained on LIDC-IDRI ratings beat training from scratch. It did not beat the unchanged public model. Fine-tuning added discrimination only with a few hundred patients or more, and this gain did not carry over to an external dataset. Sites should evaluate a public model as it is before fine-tuning it.

<!--REFERENCES-->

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
{{TABLE1}}
| Held-out NLST | {{nNp}} | {{nNn}} | {{nNm}} | – |
| LIDC-protocol subset | {{nLp}} | {{nLn}} | {{nLm}} | – |
| DLCS | {{nDp}} | – | {{nDm}} patients | – |

Ranges are over the ten subsets. Malignant counts refer to nodules, except for DLCS (patients with cancer). DLCS, Duke Lung Cancer Screening; NLST, National Lung Screening Trial

**Table 2** Mean single-run AUC by arm and number of target patients

{{TABLE2}}

Values are the mean AUC of ten single runs with two-level bootstrap 95% confidence intervals; SD is the standard deviation across runs on held-out NLST. Held-out NLST and the LIDC-protocol subset are at the nodule level; DLCS is at the patient level (maximum nodule score). The zero-shot model is the source model without target training. Size only has the same AUC at every size. ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers; NLST, National Lung Screening Trial

**Table 3** Sensitivity analysis without the output-layer initialization of Amendment A1 (held-out NLST)

{{TABLE3}}

A1, binary layer initialized at the source decision; random, randomly initialized binary layer with a sign check on training data. Values are mean single-run AUC (95% CI) and the range over ten runs. ^a^ Differs from scratch at the same size (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve

<!--FIGURES-->

**Fig. 1** Study design. A compact three-dimensional CNN pretrained on LIDC-IDRI radiologist ratings was adapted to ten random patient subsets of LUNA25 at each of five sizes with three transfer strategies. It was compared with training from scratch, with the unchanged (zero-shot) model, and with two other reference models. All models were tested on held-out NLST patients not in LUNA25, on its LIDC-protocol subset, and on the external DLCS dataset

**Fig. 2** Mean single-run area under the curve (AUC) against the number of LUNA25 training patients on (a) held-out NLST, nodule level, (b) the LIDC-protocol subset of held-out NLST, and (c) external DLCS, patient level. Bars are two-level bootstrap 95% confidence intervals. The horizontal line and gray band show the zero-shot LIDC model and its 95% confidence interval. Points are slightly offset horizontally for readability

**Fig. 3** Paired AUC differences with two-level bootstrap 95% confidence intervals. (a) Transfer arms minus scratch on held-out NLST. (b) Fine-tuned arms and scratch minus the zero-shot model on held-out NLST. (c) The same as (b) on external DLCS. The dashed line marks no difference

**Fig. 4** Single-run AUCs on held-out NLST with 106 (a) and 212 (b) LUNA25 training patients. Each marker is one of ten runs; horizontal bars mark the mean. Arms marked "random" used a randomly initialized output layer. The dashed line marks the zero-shot LIDC model
