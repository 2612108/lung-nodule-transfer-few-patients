# Bài 9 – Transfer learning for lung nodule malignancy across datasets (plan, 04/12/2026)
Target journal (user + advisor agreed 04/12): **Biomedical Engineering Letters** (Springer, hybrid → free route).
Backups in order: Radiological Physics and Technology → J Medical and Biological Engineering (all Springer).
Before submission: user checks SCImago quartile + Clarivate MJL by hand; read BMEL Guide for Authors; blind mock review.

## Design (freeze as protocol before training)
- Sources: 3D CNN trained on LIDC-IDRI; 3D CNN trained on LUNA25; FMCIB (public CT foundation model).
- Directions: LIDC→LUNA25 and LUNA25→LIDC (asymmetry: LIDC = radiologist ratings, LUNA25 = confirmed outcome).
- Strategies on target: scratch | frozen + linear head | last-block fine-tune | full fine-tune (LP-FT optional).
- Target fractions 5/10/25/50/100% of training patients; 3 seeds; patient-level splits; hyper-parameters fixed in
  advance (no tuning on test).
- Always report a size-only baseline. Endpoint: AUC vs number of target patients; "cases saved" with a
  prespecified margin and bootstrap CIs over repeated subsamples.
- Test sets: NLST held-out (call it "held-out NLST", not external) + DLCS as true external test (question differs from
  bài 3/4/8; no reuse of their analyses). Check LIDC–NLST patient overlap.
- Lit: lit/novelty_and_journals.md (closest: Obreja RYAI 2025; Tushar arXiv 2405.04605 and 2608.07857; Pai NMI 2024).

## Schedule
GPU queue: bài 6 A7 (ends ~04/12 evening) → bài 8 D4 DLCS re-score (short) → **bài 9 training (~2–3 days)** → bài 10 ESP32.
CPU meanwhile: bài 8 analyses; bài 9 protocol + data splits + training scripts ready before the GPU frees up.
