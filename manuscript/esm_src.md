**Table S1** Patient-level AUC on DLCS within strata of patient diameter (largest annotated nodule)

{{TABLES1}}

Values are the mean AUC of three cross-fitting repeats (patient bootstrap 95% confidence intervals, 2000 resamples). Strata: below 8 mm, {{st1}}; 8 to <15 mm, {{st2}}; 15 mm or more, {{st3}}. ^b^ Differs from the zero-shot model; ^c^ differs from diameter (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; DLCS, Duke Lung Cancer Screening

**Table S2** Secondary analysis: mean single-run AUC by arm and number of LUNA25 training patients

{{TABLES2}}

Values are the mean AUC of ten single runs with two-level bootstrap 95% confidence intervals (2000 replicates); SD is the standard deviation across runs on held-out NLST. Held-out NLST and its LIDC-protocol subset are at the nodule level; DLCS is at the patient level. These DLCS values are for models trained only on LUNA25. FMCIB probe: logistic regression on frozen features of the FMCIB foundation model (regularization fixed in the protocol). Annotated diameter: nodule diameter from the expert annotation (DLCS: patient maximum). ^a^ Differs from scratch at the same size; ^b^ differs from the zero-shot model (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve; FMCIB, foundation model for cancer imaging biomarkers; NLST, National Lung Screening Trial

**Table S3** Secondary analysis: transfer arms with the output-layer initialization of Amendment A1 and with a random output layer (held-out NLST)

{{TABLE3}}

A1, binary layer initialized at the source decision; random, randomly initialized binary layer with a sign check on training data (score flipped if the AUC on the run's own training patients was below 0.5). The sign check flipped {{nflip}} run (head retraining, 212 patients); this run is the one with AUC 0.50. Values are mean single-run AUC (95% CI) and the range over ten runs. ^a^ Differs from scratch at the same size (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve

**Table S4** Secondary analysis: patient-level AUC and nodule-level AUC within diameter strata on held-out NLST

{{TABLE4}}

Values are mean single-run AUC with two-level bootstrap 95% confidence intervals (1000 replicates). Patient level: patient score is the maximum nodule score; {{nNcp}} of {{nNp}} patients had cancer; annotated diameter reached {{sNp}}. Strata: {{nS1}} nodules ({{mS1}} malignant) below 10 mm and {{nS2}} ({{mS2}} malignant) at 10 to 20 mm; of {{nS3}} nodules of 20 mm or more, {{mS3}} were malignant. ^b^ Differs from the zero-shot model (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve
