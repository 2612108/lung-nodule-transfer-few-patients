# Online Resource 1

**Fine-tuning a rating-pretrained lung nodule model with few outcome-labeled patients: comparison with training from scratch and with the unchanged model**

Biomedical Engineering Letters. Quang-Tuyen Lai, Thanh-Nghia Nguyen. Corresponding author: nghiant@hcmute.edu.vn

**Table S1** Sensitivity analysis without the output-layer initialization of Amendment A1 (held-out NLST)

| Arm | Output layer | 106 patients | 212 patients |
|---|---|---|---|
| Head retraining | A1 | 0.853 (0.807–0.889)^a^; 0.69 to 0.90 | 0.868 (0.845–0.889); 0.85 to 0.90 |
|  | Random | 0.808 (0.703–0.878); 0.41 to 0.90 | 0.830 (0.746–0.883); 0.50 to 0.89 |
| Last-block fine-tuning | A1 | 0.871 (0.846–0.893)^a^; 0.82 to 0.90 | 0.881 (0.859–0.902)^a^; 0.85 to 0.90 |
|  | Random | 0.813 (0.705–0.882); 0.40 to 0.90 | 0.878 (0.855–0.900)^a^; 0.83 to 0.90 |
| Full fine-tuning | A1 | 0.867 (0.843–0.889)^a^; 0.82 to 0.89 | 0.883 (0.863–0.903)^a^; 0.86 to 0.90 |
|  | Random | 0.849 (0.818–0.876)^a^; 0.79 to 0.89 | 0.879 (0.857–0.900)^a^; 0.85 to 0.90 |
| Scratch | Random | 0.793 (0.759–0.826); 0.71 to 0.85 | 0.848 (0.815–0.877); 0.78 to 0.90 |

A1, binary layer initialized at the source decision; random, randomly initialized binary layer with a sign check on training data. Values are mean single-run AUC (95% CI) and the range over ten runs. ^a^ Differs from scratch at the same size (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve

**Table S2** Post hoc analyses on held-out NLST: patient-level AUC and nodule-level AUC within diameter strata

| Arm | Patients | Patient level | Below 10 mm | 10 to 20 mm |
|---|---|---|---|---|
| Zero-shot LIDC | 0 | 0.845 (0.813–0.877) | 0.781 (0.714–0.841) | 0.850 (0.801–0.899) |
| Scratch | 106 | 0.708 (0.646–0.759)^b^ | 0.707 (0.643–0.766) | 0.681 (0.620–0.736)^b^ |
|  | 212 | 0.778 (0.733–0.819)^b^ | 0.777 (0.721–0.825) | 0.705 (0.654–0.757)^b^ |
|  | 530 | 0.853 (0.824–0.880) | 0.835 (0.789–0.875)^b^ | 0.765 (0.716–0.815)^b^ |
|  | 1060 | 0.874 (0.847–0.899)^b^ | 0.856 (0.809–0.896)^b^ | 0.798 (0.749–0.848)^b^ |
|  | 2120 | 0.881 (0.854–0.905)^b^ | 0.869 (0.830–0.905)^b^ | 0.802 (0.749–0.853) |
| Last-block fine-tuning | 106 | 0.827 (0.793–0.860) | 0.790 (0.727–0.846) | 0.790 (0.733–0.848)^b^ |
|  | 212 | 0.842 (0.812–0.872) | 0.805 (0.744–0.852) | 0.785 (0.736–0.844)^b^ |
|  | 530 | 0.866 (0.837–0.894) | 0.831 (0.773–0.875)^b^ | 0.806 (0.751–0.862)^b^ |
|  | 1060 | 0.879 (0.851–0.906)^b^ | 0.846 (0.794–0.887)^b^ | 0.824 (0.776–0.881) |
|  | 2120 | 0.878 (0.850–0.904)^b^ | 0.850 (0.804–0.890)^b^ | 0.824 (0.779–0.875) |
| Full fine-tuning | 106 | 0.816 (0.782–0.850) | 0.772 (0.700–0.835) | 0.781 (0.731–0.833)^b^ |
|  | 212 | 0.840 (0.811–0.867) | 0.798 (0.740–0.844) | 0.778 (0.726–0.832)^b^ |
|  | 530 | 0.870 (0.842–0.896)^b^ | 0.834 (0.778–0.877)^b^ | 0.794 (0.741–0.848)^b^ |
|  | 1060 | 0.875 (0.848–0.902)^b^ | 0.850 (0.802–0.897)^b^ | 0.798 (0.753–0.851)^b^ |
|  | 2120 | 0.879 (0.852–0.905)^b^ | 0.862 (0.817–0.900)^b^ | 0.803 (0.758–0.851) |

Values are mean single-run AUC with two-level bootstrap 95% confidence intervals. Patient level: patient score is the maximum nodule score; 347 of 648 patients had cancer. Strata: 1873 nodules (86 malignant) below 10 mm and 276 (198 malignant) at 10 to 20 mm. ^b^ Differs from the zero-shot model (95% CI of the paired difference excludes 0). AUC, area under the receiver operating characteristic curve

