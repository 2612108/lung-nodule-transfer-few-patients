# Paper TL: novelty check and journal candidates (4 Dec 2026)

Planned study: a small 3D CNN for nodule malignancy. Sources are LIDC-IDRI, LUNA25 (NLST-derived) and FMCIB. Transfer runs LIDC→LUNA25 and LUNA25→LIDC. Strategies are scratch, linear probe, last-block fine-tuning, full fine-tuning and LP-FT. Target data is used at 5–100%. The endpoint is AUC against the number of target patients and the number of target cases that transfer saves. The final test is an independent NLST nodule set.

Sources searched: Europe PMC REST, PubMed eutils, OpenAlex, the arXiv API and Crossref, all with a generic User-Agent. Raw outputs are in `search_raw/`. Abstracts came from the API records. I read no full texts.

---

## 1. Closest published work (2019–2026)

| # | Paper | What they did (from the abstract) | Overlap with our plan |
|---|---|---|---|
| 1 | **Obreja B, Bosma JS, Venkadesh KV, Saghir Z, Prokop M, Jacobs C.** *Characterizing the Impact of Training Data on Generalizability: Application in Deep Learning to Estimate Lung Nodule Malignancy Risk.* Radiology: AI 2025. doi:10.1148/ryai.240636 | Trained a nodule malignancy AI on NLST subsets from 1.25% to 100% of 16,077 nodules. External test was DLCST (883 nodules). They found the training size at which performance became non-inferior to the full-data model and to 11 clinicians. | **Highest overlap on the learning-curve endpoint.** It uses a noninferiority-margin design. It has no transfer learning and no comparison of pretrained sources. |
| 2 | **Pai S, Bontempi D, … Aerts HJWL.** *Foundation model for cancer imaging biomarkers* (FMCIB). Nat Mach Intell 2024. doi:10.1038/s42256-024-00807-9 | Self-supervised encoder trained on 11,467 lesions. It beat supervised and other pretrained models "especially when training dataset sizes were very limited." The downstream tasks include nodule malignancy (LUNA16), with linear probing and fine-tuning at reduced data fractions. | Covers FMCIB vs scratch at data fractions on LIDC-derived nodules. Cross-dataset LIDC↔NLST transfer is not covered. |
| 3 | **Tushar FI, Wang A, Dahal L, Samei E, Harowicz MR, Kalpathy-Cramer J, …** *Reproducible Benchmarking for Lung Nodule Detection and Malignancy Classification Across Multiple Low-Dose CT Datasets.* arXiv:2405.04605 (v5) | Development set was DLCS. External sets were LUNA16/LIDC, NLST-3D and LUNA25. Five malignancy strategies were compared: random-init ResNet50, Models Genesis, Med3D, FMCIB, and a "Strategic Warm-Start". | **Highest overlap on pretrained-source × cross-dataset.** It has no target-size learning curve and no frozen vs partial vs full comparison. I found no journal version through Crossref, so treat it as a preprint. |
| 4 | **Tushar FI, Adamo S, Rubin GD.** *Distilling CT Foundation Models into Editable Concept Bottlenecks for Lung Nodule Malignancy Prediction.* arXiv:2608.07857 (2026) | Used frozen FMCIB and CT-FM embeddings. Concept heads were trained on LIDC, the malignancy model on LUNA25, and testing was on DLCS. The external AUC was about 0.72–0.73, the same as **nodule size alone (0.73)**. Embedding-only probes gave 0.60–0.67. | Same datasets as ours (LIDC→LUNA25 plus FMCIB). It warns that frozen-FMCIB linear probes can fall below the size baseline. |
| 5 | **Veasey BP, Amini AA.** *Low-Rank Adaptation of Pre-Trained Large Vision Models for Improved Lung Nodule Malignancy Classification.* IEEE OJEMB 2025. doi:10.1109/ojemb.2025.3530841 | Compared LoRA with conventional fine-tuning for SSL-pretrained large vision models on NLSTx and LIDC. Reports +3% AUC with 89.9% fewer parameters. The NLSTx labels are public. | Compares adaptation strategies on NLST+LIDC. It does not study learning curves or cross-dataset transfer direction. |
| 6 | **Chen JR, Hou KY, Wang YC, Lin SP, Mo YH, Peng SC, Lu CF.** *Enhanced Malignancy Prediction of Small Lung Nodules in Different Populations Using Transfer Learning on LDCT.* Diagnostics 2025. doi:10.3390/diagnostics15121460 | Transferred models in both directions between NLST (600 small nodules) and a private Taiwanese set (669). Reports that TL improved AUC. | Same bidirectional cross-dataset TL idea. It used a private target, a single strategy and no learning curve. |
| 7 | **Su C, Ding Q, Wang S, Xia H, Fu Y.** *Data expansion and local tuning…* Technol Health Care 2026. doi:10.1177/09287329261508375 | Varied training-set size, with accuracy saturating. Local fine-tuning raised cross-centre accuracy from 53.6% to 85.4%. | Combines training size and local fine-tuning. Private data, detection plus classification, weak methods. |
| 8 | **McConnell N, … (SUMMIT Consortium).** *TANGERINE: computationally frugal open-source chest CT foundation model.* Commun Med 2026. doi:10.1038/s43856-025-01328-1 | A 3D MAE foundation model. It is "comparable or superior using only a fraction of fine-tuning data" on 14 tasks, including lung cancer. | Data-fraction analysis for a chest CT foundation model. It works at scan level, not on nodule-crop small CNNs. |
| 9 | **Masquelin AHP, San José Estépar R.** *Pretraining on Chronic Lung Inflammatory Disease Datasets… using Masked Autoencoders.* MICCAI 2026. doi:10.1007/978-3-032-05169-1_47 | MAE pretrained on COPDGene beat self-pretraining on NLST and supervised NLST training for indeterminate nodules (AUC 0.931). | Shows that the choice of pretraining source matters for NLST nodules. |
| 10 | **Huang H, Wu R, Li Y, Peng C.** *Self-Supervised Transfer Learning Based on Domain Adaptation for Benign-Malignant Lung Nodule Classification.* IEEE JBHI 2022. doi:10.1109/jbhi.2022.3171851 | SSL plus domain-adaptation 3D CNN, evaluated on LIDC only (AUC 95.8%). | Older-style single-dataset work. Mainly useful as background. |
| 11 | **Gouveia M, Oliveira HP, Pereira T.** *Mitigating Label Noise and Concept Shift in LIDC-IDRI for Domain Generalisation in Lung Nodule Malignancy Classification.* IFMBE Proc 2026. doi:10.1007/978-3-032-37739-5_17 | No abstract in OpenAlex. The title shows it targets LIDC label noise and concept shift for domain generalisation. | Directly relevant to the LIDC↔LUNA25 label-semantics gap. **Not verified beyond the title.** |
| 12 | **Peeters D, Obreja B, … Jacobs C.** *LUNA25 Challenge.* Radiology: AI 2026. doi:10.1148/ryai.260179 | 555 malignant and 5,608 benign NLST nodules for development. External test was 468 size-matched nodules from 3 European trials. The best AI had AUC 0.78 vs 0.70 for radiologists. | The dataset reference and a performance anchor for LUNA25. |

Background papers (all verified DOIs): Models Genesis, MICCAI 2019 / MedIA 2021 (10.1016/j.media.2020.101840). Tariq et al. JMI 2024, SSL training strategies for chest CT (10.1117/1.jmi.11.6.064003). Medical-to-medical TL for LDCT nodule detection, JMI 2024 (10.1117/1.jmi.11.4.044502). Park et al. SPIE 2025, FMCIB feature robustness to kernel and slice thickness (10.1117/12.3049089). Luo et al. 2025/ISBI 2026, data-efficient YOLOv11 detection on LUNA25 at 10/20/50% data (arXiv 2510.26923). Gallée et al. LNCS 2026, *20 Annotated Samples for Explainable Lung Nodule Classification* (10.1007/978-3-032-17611-0_9).

### Verdict

**The study can still be published, but only as an applied or benchmark paper in a Q2–Q3 journal, not as a methods contribution.** Each part already exists separately:
- Learning curve with a noninferiority margin: Obreja 2025.
- Pretrained-source comparison across LIDC/NLST/LUNA25 including FMCIB: Tushar 2024 arXiv.
- FMCIB vs scratch at data fractions on LIDC nodules: Pai 2024.
- LoRA vs fine-tuning on NLST+LIDC: Veasey 2025.
- Bidirectional cross-population TL: Chen 2025.

No paper I found combines all of the following:
- (i) **both directions** of LIDC↔LUNA25;
- (ii) **four or five adaptation depths** (LP, last block, full, LP-FT) × **three sources**, including FMCIB;
- (iii) **target-size learning curves** reported as "target patients saved" with CIs from repeated subsampling;
- (iv) **a nodule-size baseline**, since Tushar 2026 shows size alone gives AUC about 0.73 externally.

**Angles most likely to read as new:**
1. **Label-semantics shift.** LIDC labels are radiologist-rated malignancy. LUNA25 and NLST labels are confirmed cancer outcomes. Ask whether pretraining on "radiologist opinion" labels helps or hurts outcome-labelled targets, and whether the two directions are asymmetric.
2. **"Cases saved" as a prespecified quantity.** Use the Obreja-style noninferiority margin (e.g. ΔAUC ≥ −0.03 vs full-data scratch). Report the smallest target n per strategy, with bootstrap CIs, over repeated subsamples (at least 5 seeds per fraction).
3. **Gain beyond size.** Report every curve next to a size-only logistic baseline, and on a size-matched subset. This answers the Tushar 2026 finding and the lessons memo ("baselines, no overclaim").
4. Practical guidance on **which adaptation depth to use at which target n**, for low-resource sites.

**Design risk to fix before running.** LUNA25 is built from NLST, so a test set "from NLST" is not independent of the LUNA25 source or target domain. Reviewers will call it internal or temporal validation at best. Two options:
- (a) Use a patient-disjoint NLST set and call it a "held-out NLST set", not external.
- (b) Add a truly external set: DLCS, which the group already has from bài 8, or LNDb.

Also confirm that LIDC and LUNA25/NLST patients do not overlap. LIDC includes no NLST cases as far as I know, but **this is unverified.**

---

## 2. Candidate journals (not used by the group, free to publish, ranked by speed + free + fit)

Speed data has two sources. "Rec→Acc" is the median days from received to accepted, which I computed myself from PubMed history dates for articles dated 2025–2026, with n = articles that had both dates (`search_raw/pubmed_received_accepted_2025_2026.json`). "1st decision" comes from the Springer journal-page figure as shown in a web-search snippet; link.springer.com blocked direct fetching. Publisher, hybrid status and the list-price APC for the optional OA route come from OpenAlex `sources` (`search_raw/oa_src_*.json`). Direct access to SCImago, journalmetrics.org and Springer was blocked by bot checks, so the quartiles below come from aggregator snippets (Resurchify, SciJournal, researcher.life) that cite SCImago. **Check each quartile on scimagojr.com before submitting.** I found **no published acceptance rate** for any candidate.

| Rank | Journal (publisher) | Free route? | Index / quartile (source) | Speed | Fit: example papers 2023–2026 | Flags |
|---|---|---|---|---|---|---|
| 1 | **Radiological Physics and Technology** (Springer; Japanese Society of Radiological Technology) | Hybrid. Subscription route free. Optional OA list APC USD 3,990 (OpenAlex). | Scopus + SCIE (Springer page, unverified here). SJR ~0.37–0.40, **Q3** (researcher.life, SciJournal; unverified) | 1st decision **10 d** (Springer snippet, older metric). Rec→Acc **110 d** (IQR 76–153, n=148) | YOLO + 3D NN nodule identification, 2024, 10.1007/s12194-023-00756-9; VQ-VAE anomaly detection in lung CT, 2025, 10.1007/s12194-024-00851-5 | Good technical fit, moderate bar. Low risk. |
| 2 | **Biomedical Engineering Letters** (Springer; Korean Society of Medical & Biological Eng.) | Hybrid, free route. Optional APC USD 3,890. | Scopus + SCIE. SJR 0.663 (2024), IF 2.8 (2024). Quartile **Q2/Q3, unverified** | 1st decision **24 d** (Springer snippet). Rec→Acc **104 d** (IQR 77–142, n=146) | Expert-informed active pulmonary nodule segmentation, 2025, 10.1007/s13534-025-00474-8; Lung nodule synthesis with multi-confidence masks, 2025, 10.1007/s13534-025-00490-8 | Low risk. Good balance of speed and fit. |
| 3 | **Japanese Journal of Radiology** (Springer; Japan Radiological Society) | Hybrid, free route. Optional APC USD 4,090. | SCIE + Scopus. SJR 0.757, **Q2** (SCImago 2024 row in snippet) | Rec→Acc **70 d**, the fastest (IQR 45–106, n=144) | External validation of DL LDCT nodule detection, 2025, 10.1007/s11604-024-01704-2; Fractal-driven self-supervised TL for lung GTV segmentation, 2026, 10.1007/s11604-025-01865-8 | Clinical radiology journal, so acceptance is harder. It wants clinical framing and a radiologist co-author. Fastest when accepted. |
| 4 | **Journal of Medical and Biological Engineering** (Springer; Taiwan BME society) | Hybrid, free route. Optional APC USD 3,390. | SCIE + Scopus (Springer page). SJR 0.406, **Q3** (Resurchify) | 1st decision **15 d** (Springer snippet). Not indexed in PubMed, so no Rec→Acc. | Attribute and malignancy analysis of lung nodule on chest CT, 2024, 10.1007/s40846-024-00895-3; Multi-perspective pulmonary nodule classification with mediastinal fat (multicentre), 2025, 10.1007/s40846-025-00946-3 | Small volume (~60–80 papers/yr). Low risk. Probably the easiest acceptance. |
| 5 | **Medical Engineering & Physics** (IPEM; Elsevier until 2025, **now IOP Publishing**, with DOIs 10.1088/1873-4030 from 2026) | Hybrid per OpenAlex (APC USD 3,170). **Access model after the IOP move is unverified.** | SCIE + Scopus. Quartile Q2/Q3, **unverified** | Rec→Acc **112 d** (IQR 89–153, n=135) | Multi-attention deep architecture to stratify lung nodule malignancy, 2025, 10.1016/j.medengphy.2025.104305; IB-MoE pulmonary nodule detection, 2026, 10.1088/1873-4030/aec5f7 | Publisher change. Check the new OA policy. |
| 6 | **Journal of Medical Imaging** (SPIE) | Hybrid. Subscription and green routes are free. Gold APC from USD 1,675 (SPIE OA page). Page charges reportedly voluntary (2012 notice, **unverified now**). | Scopus. SJR 0.523, **Q2** (Resurchify). **Web of Science: ESCI, not SCIE** (Peeref, JCR 2023; unverified) | 1st decision target ≤6 weeks (SPIE). Rec→Acc **145 d** (IQR 116–188, n=137) | Medical-to-medical TL for LDCT nodule detection, 2024, 10.1117/1.jmi.11.4.044502; SSL for chest CT training strategies, 2024, 10.1117/1.jmi.11.6.064003 | **Best topical fit.** Slower. Not SCIE, which matters if the graduation rule requires SCIE. |
| 7 | **Clinical Imaging** (Elsevier) | Hybrid, free route. Optional APC USD ~2,500–3,000 (**not checked**). | SCIE + Scopus. SJR 0.520 (SciJournal). Quartile **unverified** (likely Q2) | Rec→Acc **85 d** (IQR 62–124, n=149) | Multimodal lymph-node metastasis prediction in lung cancer, 2024, 10.1016/j.clinimag.2024.110254; AI for EBUS lymph-node metastases (meta-analysis), 2025, 10.1016/j.clinimag.2025.110633 | Clinical readership. Few pure DL-method papers, so moderate fit. |
| 8 | **Journal of X-Ray Science and Technology** (IOS Press, now SAGE) | Hybrid per OpenAlex (optional APC USD 3,900). | SCIE + Scopus. Quartile Q3, **unverified** | PubMed records have no received/accepted dates, so speed is **unknown** | MSM-ViT for pulmonary nodule classification, 2023, 10.3233/xst-230014; Deep transfer learning features for LN metastasis in NSCLC, 2024, 10.3233/xst-230326 | Good CT fit. Speed unverified. |

**Considered and rejected:**
- *Physical and Engineering Sciences in Medicine*: 1st decision 13 d, but Rec→Acc **240 d** (IQR 161–366), so it is slow.
- *IJCARS*: Rec→Acc 139 d, and the fit is surgical or interventional.
- *International Journal of Imaging Systems and Technology* (Wiley): **flag**. It published a 2026 retraction of a lung-nodule paper (10.1002/ima.70364), consistent with the Wiley/Hindawi paper-mill clean-ups, and its speed could not be measured.
- *Current Medical Imaging* (Bentham): now **fully OA under CC-BY, so an APC applies**. IF 1.1, ranked 125/128 in Radiology. Avoid.
- *Quantitative Imaging in Medicine and Surgery*: full OA with an APC.
- *Academic Radiology*: likely Q1, and a high bar.
- *Multimedia Tools and Applications*, *BSPC*: off-topic or a high volume of weak papers.

**On-hold or discontinued check:** I found no on-hold, discontinued or delisting notice for ranks 1–8 in the web results. I could not open the Scopus discontinued-titles list or the Clarivate Master Journal List directly. **Do that check by hand before submitting.** No predatory risk among ranks 1–8. All are society or major-publisher journals.

**Suggested order:**
1. Biomedical Engineering Letters or Radiological Physics and Technology: fast, free, good fit, moderate bar.
2. Journal of Medical and Biological Engineering, as the easy fallback.
3. Japanese Journal of Radiology, only if the paper gains a clinical framing.
4. Journal of Medical Imaging if topical fit matters more than SCIE status.
