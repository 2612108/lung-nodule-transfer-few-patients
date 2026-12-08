# Mock review r13 (paper-reviewer, model fable) — 08/12/2026 — MAJOR (borderline reject on contribution)
Input: manuscript after Amendment A8 (nested tuning, ten repeats, calibration; commit 43ee57a).
Verified / actioned:
- Abstract "No primary arm exceeded the zero-shot model": TRUE (9/15 cells numerically above) → "significantly exceeded".
- Headline +0.098 is the optimistic three-repeat value: TRUE (ten repeats +0.078) → added to Abstract.
- Last-block vs zero-shot at 100 loses significance under the 3-repeat two-level bootstrap: TRUE (−0.026, −0.058 to 0.008); the 10-repeat analysis makes it significant (Table S15).
- Calibration/thresholds in-sample only: TRUE → new post hoc analysis src/analyze_recal.py (results/summary_recal.json): zero-shot recalibrated on 100 training patients intercept 0.10, slope 0.82 (unrecalibrated −2.27, 0.50); cross-fitted 90%-spec thresholds hold specificity 0.90; sensitivity zero-shot ~0.43, diameter ~0.46, Lung-RADS ~0.58 → Results, Discussion, Table S16b.
- Table 2 vs S6 CIs differ (2000 vs 10,000): TRUE → note restored.
- "three LUNA25-trained models" vs "ten runs": TRUE ambiguity → clarified.
- lfF range lacks sizes: TRUE → "at 100 and 400 patients" restored.
- Lung-RADS row lacks post hoc mark: TRUE → added.
- "internal review / after review" wording: TRUE → neutral wording.
- 40-word sentence: TRUE → split.
- Marginal refs: bmel_alter filler removed, replaced by bmel_chen (lung nodule synthesis, BMEL). Other BMEL refs kept (target-journal rule).
- Diameter provenance: blinding not reported → limitation.
Not done (design-level; needs user decision): new prespecified low-data recipe (early stopping, L2-SP) as the main curve; independent external cohort; Brock/clinical variables (not in DLCS release); subgroup by nodule type/demographics; CLAIM checklist file; split ID lists (DLCS IDs must stay local).
Claims judged FALSE / partly: word count "about 5,900" — script counts 5990 all-inclusive (OK); NLST sentence in Abstract — r12 asked to add it, kept but shortened.
