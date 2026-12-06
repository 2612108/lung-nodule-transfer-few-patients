# Transfer learning for lung nodule malignancy classification with few target patients: a learning-curve study with held-out and external testing

Quang-Tuyen Lai^1^ (ORCID 0009-0003-9898-9696), Thanh-Nghia Nguyen^1,*^ (ORCID 0000-0001-7366-2257)

^1^ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

^*^ Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn

**Acknowledgments** The authors thank the teams that built and shared the LIDC-IDRI, LUNA25, NLST, NLST-Sybil, NLSTSeg, LIDC-annot-NLST501, and Duke Lung Cancer Screening datasets.

## Abstract

**Purpose** A screening site that trains its own nodule malignancy model often has only a few hundred patients with confirmed outcomes. We asked how much pretraining on public radiologist ratings helps, which layers to retrain, and when the benefit disappears.

**Methods** A three-dimensional convolutional neural network (0.21 million parameters) was pretrained on LIDC-IDRI radiologist ratings. It was then adapted to nested patient subsets of LUNA25 (5% to 100%; 106 to 2120 patients; 12 to 555 cancers) by head retraining, last-block fine-tuning, or full fine-tuning, and compared with training from scratch (three seeds; settings fixed in a protocol). The primary test set was {{nNp}} National Lung Screening Trial (NLST) patients not in LUNA25 ({{nNn}} nodules, {{nNm}} malignant). The external test set was the Duke Lung Cancer Screening dataset ({{nDp}} patients, {{nDm}} with cancer).

**Results** With 106 patients, full fine-tuning reached an area under the curve (AUC) of {{n:full_0.05}} on held-out NLST versus {{n:scratch_0.05}} from scratch (difference {{dN:full_0.05}}). Single training runs were more stable after transfer (AUC {{s:full_0.05}} vs {{s:scratch_0.05}}). The gain was {{dNs:full_0.1}} with 212 patients and absent from 530 patients onward. Head retraining was worse than scratch from 530 patients onward. On the external set, transfer helped only with 106 patients ({{dDs:full_0.05}}). A foundation-model probe and nodule size were weaker.

**Conclusion** Starting from a public rating-trained model is worthwhile when fewer than about 200 outcome-labeled patients are available; beyond about 500 patients, training from scratch is as good.

**Keywords** Lung neoplasms · Pulmonary nodule · Transfer learning · Deep learning · Computed tomography · Sample size

## Introduction

Low-dose computed tomography (CT) screening reduces lung cancer mortality [{{c:nlst,nelson}}], but most screen-detected nodules are benign, and deciding which nodules need work-up remains difficult [{{c:fleischner}}]. Deep learning models estimate nodule malignancy with high discrimination when they are trained on thousands of screening examinations [{{c:ardila,venk21,sybil}}]. Most hospitals and screening programs, however, cannot assemble such data. Labels need pathology or long follow-up, and expert annotation is costly [{{c:willemink,bmel_tan}}]. A new site may have only a few hundred patients with confirmed outcomes.

Two remedies are common when labels are scarce. One is to create more training data, for example by synthesis [{{c:bmel_mert,bmel_chen}}] or by semi-supervised and self-supervised learning [{{c:bmel_xiao,bmel_choi}}]. The other is transfer learning: start from a model trained on another dataset and adapt it to the target data [{{c:tajbakhsh,shin,bmel_liu}}]. For medical images, the value of transfer depends on the size of the target set, on how close the source task is to the target task, and on how much of the network is retrained [{{c:raghu,kornblith,heimagenet,taher}}]. Retraining only the output layer keeps the source features, while full fine-tuning can adapt them but may also distort them [{{c:kumar}}]. For three-dimensional CT, pretrained models such as Models Genesis, Med3D, and the FMCIB foundation model have been proposed as starting points [{{c:genesis,med3d,fmcib}}].

For lung nodules, the evidence on these questions is incomplete. Obreja et al. measured how performance grows with the size of the training set, but without transfer [{{c:obreja}}]. Tushar et al. compared several pretrained starting points across screening datasets, but at a single training size [{{c:tushar}}]. Other studies transferred models between populations or compared adaptation methods, again at one training size [{{c:chen25,veasey}}]. In addition, the largest public nodule dataset with expert labels, LIDC-IDRI, carries radiologist ratings of suspected malignancy rather than confirmed diagnoses [{{c:lidc}}]. Whether a model trained on such ratings is a useful starting point for outcome-labeled screening data has not been measured across target sizes.

We therefore asked three practical questions. First, how much does starting from a public model pretrained on LIDC-IDRI ratings improve discrimination when a site has few outcome-labeled patients? Second, which part of the network should be retrained? Third, at what number of target patients does the benefit disappear? We answered them with a prespecified learning-curve study on public screening data, with a held-out test set and an external test set.

## Materials and methods

### Study design

The study followed a written protocol that fixed the data, training settings, arms, and analyses before any training run (repository commit 98aa337). One amendment was made after smoke tests and before the main runs (commit 8da03e2; see Model adaptation). The design is summarized in Fig. 1. No test data were used for training, model selection, or any setting.

### Data

*Source data.* LIDC-IDRI contains thoracic CT scans with nodules of 3 mm or larger marked by up to four radiologists, who rated the likelihood of malignancy from 1 to 5 [{{c:lidc}}]. Nodules were grouped by the mean rating into benign (below 2.5), indeterminate (2.5 to below 3.5), and malignant (3.5 or higher). The source model used 733 patients with 2259 nodules. Patients with a pathology diagnosis record were kept out of source training.

*Target data.* LUNA25 is a public development set of nodules from NLST participants [{{c:luna25img,luna25ann}}]. It contains 2120 patients with 6163 annotated nodules, of which 555 are labeled malignant from the NLST cancer outcome. LUNA25 served only as the target training pool.

*Held-out NLST test set (primary).* CT series and three independent expert annotation collections were obtained from the National Cancer Institute Imaging Data Commons [{{c:idc,nlstds}}]: NLST-Sybil bounding boxes of screen-detected cancers [{{c:sybil,sybilds}}], NLSTSeg lesion segmentations [{{c:nlstseg}}], and LIDC-annot-NLST501, in which four radiologists per scan marked nodules with the LIDC protocol [{{c:lidcnlst}}]. A lesion was malignant if it matched a cancer annotated in NLST-Sybil or NLSTSeg on the examination of the diagnosis year. It was benign if it was a LIDC-protocol nodule in a participant without a lung cancer diagnosis during the trial. Lesions without a clear reference standard and cancer locations on earlier examinations were excluded. All participants in LUNA25 were removed. The test set had {{nNp}} patients with {{nNn}} nodules, {{nNm}} of them malignant. Because these patients come from the same trial as LUNA25, we call this set held-out rather than external.

*External test set (secondary).* The Duke Lung Cancer Screening (DLCS) dataset contains annotated nodules on one screening CT per patient from a different institution, period, and scanner fleet [{{c:dlcs,dlcsds}}]. It had {{nDp}} patients, {{nDm}} labeled as having lung cancer. Because DLCS gives the cancer label per patient, the patient score was the maximum nodule score.

### Preprocessing

The same preprocessing was applied to all datasets. Each nodule was cut from the CT volume around its annotated center, resampled to 1-mm isotropic voxels, padded or cropped to 64 × 64 × 64 mm, and windowed from −1000 to 400 HU, scaled to [0, 1]. The network received the central 32-mm cube. Training used random flips, 90° rotations, shifts of up to 4 voxels, and small intensity changes.

### Network and source training

The network was a compact three-dimensional residual CNN [{{c:he16}}] with 0.21 million parameters. It had a 16-channel input convolution, two residual blocks with 32 and 64 channels, each followed by max pooling, global average pooling, a 32-unit fully connected layer with dropout of 0.4, and a three-class output for the LIDC groups. Three source models (seeds 0 to 2) were trained on LIDC-IDRI for 60 epochs with AdamW [{{c:loshchilov}}] (learning rate 10^−3^, weight decay 10^−3^, batch size 32, cosine schedule with 5 warm-up epochs, class-weighted cross-entropy). The checkpoint with the best macro F1 score on a LIDC validation split of 110 patients was kept. The source models never saw LUNA25, NLST, or DLCS images.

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

Three reference models used the same subsets. The *zero-shot LIDC model* applied the source models without target training; its score was the softmax probability of the malignant class. The *size-only model* was a logistic regression on the log of the automatic nodule diameter, measured in the same way in every dataset (largest sphere inside the −400 HU mask within 5 mm of the nodule center). The *FMCIB probe* was a logistic regression (regularization C = 3 × 10^−4^, class-balanced, fixed in advance) on frozen features of the FMCIB foundation model [{{c:fmcib}}].

### Statistical analysis

The primary endpoint was the nodule-level area under the receiver operating characteristic curve (AUC) on held-out NLST for each arm and fraction. As prespecified, the scores of the three seeds were averaged, and the AUC of the averaged score was reported. To show what a single training run gives, the mean and standard deviation (SD) of the three single-run AUCs were also reported. Confidence intervals (CIs) came from 2000 bootstrap resamples of patients, keeping all nodules of a patient together [{{c:efron}}]. The primary comparison was each transfer arm against scratch at the same fraction, using the paired difference over the same resamples. DLCS AUCs were computed at the patient level with a patient bootstrap. A prespecified equivalence criterion asked at which fraction the lower 95% bound of an arm's AUC exceeded the AUC of scratch with all data minus 0.02. Comparisons with the zero-shot model were not prespecified and are labeled post hoc. Reporting followed the Checklist for Artificial Intelligence in Medical Imaging where applicable [{{c:claim}}].

### Software and use of AI tools

Analyses used Python 3.12, PyTorch 2.11, and scikit-learn 1.9 on one NVIDIA GeForce RTX 3060 graphics card (12 GB). Training took 19 to 268 s per run. Claude (Anthropic), a large language model, was used to help write analysis code and to draft and edit the manuscript. The authors checked all code, numbers, and text and take full responsibility for them.

## Results

### Data

The target subsets and test sets are summarized in Table 1. The held-out NLST set had {{nNn}} nodules in {{nNp}} patients ({{nNm}} malignant). DLCS had {{nDp}} patients ({{nDm}} with cancer).

### Held-out NLST

Results for all arms are given in Table 2 and Fig. 2a. With 106 target patients, every transfer arm was better than scratch. Scratch reached {{N:scratch_0.05}}. Head retraining reached {{n:head_0.05}}, last-block fine-tuning {{n:last_0.05}}, and full fine-tuning {{n:full_0.05}}. The differences from scratch were {{dN:head_0.05}}, {{dN:last_0.05}}, and {{dN:full_0.05}} (Fig. 3a). With 212 patients, the gain was smaller: {{dN:last_0.1}} for last-block and {{dN:full_0.1}} for full fine-tuning, while head retraining did not differ from scratch ({{dN:head_0.1}}).

From 530 patients onward, last-block and full fine-tuning were equal to scratch (differences between {{rangeLF}}). Scratch reached {{N:scratch_0.25}} with 530 patients and {{N:scratch_1.0}} with all 2120. Head retraining, in contrast, stayed near 0.91 and was worse than scratch at 530, 1060, and 2120 patients ({{dN:head_0.25}}, {{dN:head_0.5}}, and {{dN:head_1.0}}).

### Run-to-run variability

Single training runs varied much more without transfer (Fig. 3b). With 106 patients, single-run AUCs from scratch were {{seeds:scratch_0.05}} (mean {{s:scratch_0.05}}), against {{seeds:full_0.05}} for full fine-tuning (mean {{s:full_0.05}}). With 212 patients, they were {{seeds:scratch_0.1}} and {{seeds:full_0.1}}. From 530 patients onward, the SD was 0.011 or less for every arm. Averaging three runs therefore hid much of the gap at small sizes: for a site that trains one model, the expected gain from full fine-tuning with 106 patients was about {{gap1}} AUC rather than {{gapE}}.

### Reference models

The zero-shot LIDC model, with no target training, reached {{N:zeroshot_0}}, numerically higher than scratch with 106 patients. In a post hoc comparison on held-out NLST, fine-tuning on 106 patients improved on the zero-shot model ({{zN:full_0.05}} for full fine-tuning), and the improvement grew to {{zNs:full_1.0}} with all patients. The FMCIB probe reached {{n:fmcib_0.05}} to {{n:fmcib_0.5}} and was below scratch from 212 patients onward ({{dN:fmcib_0.1}} at 212 patients). Size alone reached {{N:size_1.0}}.

### Equivalence criterion

The equivalence threshold was {{thr}} (scratch with all data, {{n:scratch_1.0}}, minus 0.02). Scratch met it from 1060 patients (lower bound {{lo:scratch_0.5}}). Full fine-tuning met it at 530 patients (lower bound {{lo:full_0.25}}) but not at 1060 ({{lo:full_0.5}}). Last-block fine-tuning ({{lo:last_0.25}} at 530 patients) and head retraining never met it. For scratch, last-block, and full fine-tuning, all lower bounds from 530 patients onward lay within 0.01 of the threshold. The data therefore do not support a precise number of patients saved by transfer.

### External DLCS

On DLCS, all models reached lower AUCs than on held-out NLST (Table 2; Fig. 2b). With 106 patients, scratch reached {{D:scratch_0.05}}, and transfer helped: {{dD:last_0.05}} for last-block and {{dD:full_0.05}} for full fine-tuning. From 212 patients onward, no transfer arm was better than scratch, and all arms lay between {{rangeD}}. Last-block fine-tuning was slightly below scratch at 530 patients ({{dD:last_0.25}}). Size alone reached {{D:size_1.0}}, the zero-shot model {{D:zeroshot_0}}, and the FMCIB probe {{d:fmcib_0.05}} to {{d:fmcib_0.5}}. In a post hoc comparison, fine-tuning on 106 or 212 patients did not improve on the zero-shot model on DLCS ({{zD:full_0.05}} and {{zD:full_0.1}} for full fine-tuning), whereas scratch with 106 patients was worse than it ({{zD:scratch_0.05}}).

## Discussion

Starting from a small CNN pretrained on public radiologist ratings helped when the target site had few outcome-labeled patients. With 106 patients (12 to 31 cancers), fine-tuning raised the held-out AUC by about 0.06 and made single runs far more stable. With 212 patients, the gain was about 0.02. From about 530 patients (about 150 cancers) onward, training from scratch was as good, and freezing the convolutional layers was worse. The external test confirmed the gain only at the smallest size.

These results agree with general findings on transfer learning: pretraining helps most when target data are scarce, and its benefit fades as the target set grows [{{c:tajbakhsh,raghu,heimagenet}}]. Our data add the size at which this happens for nodule malignancy on screening CT. Obreja et al. found that a nodule model trained on only part of the NLST data could be non-inferior to one trained on all of it [{{c:obreja}}]. Our curves show the same flattening and add the transfer arms, which raise the start of the curve but not its end.

The choice of what to retrain mattered more than expected. Head retraining was competitive with 106 patients but fell behind once more data were available. Features learned from radiologist ratings on LIDC-IDRI are therefore useful but not sufficient for outcome labels. Fine-tuning the last block or the whole network let the model adapt them, and the two did not differ. This agrees with transfer benchmarks in which fine-tuning generally outperformed fixed pretrained features [{{c:kornblith,taher}}]. A practical rule follows: fine-tune at least the last block, with a lower learning rate for the pretrained layers.

The source labels are radiologist opinions, while the target labels are cancer outcomes. The zero-shot model, never trained on outcomes, still reached an AUC of {{n:zeroshot_0}} on held-out NLST. Ratings thus carry much of the information that outcome labels need. However, they are not the same: a few hundred outcome-labeled patients were enough to improve on the zero-shot model. We also found that a new output layer on top of the rating outputs could converge to an inverted solution in very small subsets. Initializing this layer at the source decision solved the problem. We report this because others reusing rating-trained models may meet the same failure.

The frozen foundation-model probe was weaker than the small task-specific network trained on the same patients. A frozen general-purpose encoder with a linear probe is therefore not a substitute for fine-tuning a task-specific model, at least for this task. Size alone reached about 0.72 on both test sets, so all learned models carried information beyond size.

The external results were weaker and less clear. On DLCS, all models reached 0.72 to 0.80, and transfer helped only with 106 patients. Even there, the fine-tuned models were no better than the unchanged LIDC model, so the gain over scratch came from the source model rather than from the target data. DLCS differs from NLST in scanners, period, and nodule annotation [{{c:dlcs}}], and the shift from LUNA25 to DLCS affected all arms in a similar way. Transfer from LIDC-IDRI therefore did not make the models more robust to a new site; it only made them better with few target patients. Larger target sets did not improve DLCS performance beyond about 530 patients either, which suggests that the remaining gap is due to dataset shift rather than to training size [{{c:varo,geirhos}}].

This study has limitations. First, the held-out NLST set comes from the same trial as LUNA25, so it tests new patients but not new scanners or populations; DLCS was added for this reason. Second, three seeds per fraction give a limited estimate of run-to-run variability, and the subsets at 5% differed in their number of cancers (12 to 31). Third, the training length was fixed by a rule rather than tuned; this is realistic for small sites but may favor some arms. Fourth, we tested one source dataset and one small network; larger networks or other sources may behave differently. Fifth, the malignant and benign nodules in the held-out set came partly from different annotation projects, which may make the task easier than in practice; this applies to all arms alike. Sixth, calibration and clinical decision thresholds were not studied.

## Conclusion

For a screening site that wants to train its own nodule malignancy model, fine-tuning a public model pretrained on LIDC-IDRI ratings is worthwhile when fewer than about 200 outcome-labeled patients are available. At least the last block should be fine-tuned. With more than about 500 patients, training from scratch is as good, and transfer from LIDC-IDRI does not by itself make the model more robust to a new institution.

<!--REFERENCES-->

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
| Held-out NLST | {{nNp}} | {{nNn}} | {{nNm}} | – |
| DLCS | {{nDp}} | – | {{nDm}} patients | – |

Ranges are over the three seeds. Malignant counts refer to nodules, except for DLCS (patients with cancer). DLCS, Duke Lung Cancer Screening; NLST, National Lung Screening Trial

**Table 2** Area under the curve by arm and number of target patients

{{TABLE2}}

AUCs are for the scores averaged over three seeds, with patient-bootstrap 95% confidence intervals. Single-run values are mean ± standard deviation of the three single-run AUCs. Held-out NLST is at the nodule level and DLCS at the patient level (maximum nodule score). Zero-shot LIDC: source model without target training (held-out NLST {{n:zeroshot_0}}; DLCS {{d:zeroshot_0}}). Size only: {{n:size_1.0}} and {{d:size_1.0}}. ^a^ Differs from scratch at the same size (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening; FMCIB, foundation model for cancer imaging biomarkers

<!--FIGURES-->

**Fig. 1** Study design. A compact three-dimensional CNN pretrained on LIDC-IDRI radiologist ratings was adapted to nested patient subsets of LUNA25 with three transfer strategies and compared with training from scratch and three reference models. All models were tested on held-out NLST patients not in LUNA25 and on the external DLCS dataset

**Fig. 2** Area under the curve (AUC) against the number of LUNA25 training patients on (a) held-out NLST, nodule level, and (b) external DLCS, patient level. Points are the AUCs of scores averaged over three seeds; bars are patient-bootstrap 95% confidence intervals. Horizontal lines show the zero-shot LIDC model and the size-only model trained on all patients. Points are slightly offset horizontally for readability

**Fig. 3** (a) Paired AUC difference between each transfer arm and scratch at the same number of patients on held-out NLST, with patient-bootstrap 95% confidence intervals; the gray band marks ±0.02. (b) Standard deviation of single-run AUCs across the three seeds on held-out NLST
