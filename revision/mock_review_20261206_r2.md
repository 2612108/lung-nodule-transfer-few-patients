# Bài 9 – blind mock review r2 (06/12/2026), new paper-reviewer agent, target BMEL. Recommendation: MAJOR REVISION

Manuscript reviewed: A2 rewrite (commit 9449b8a). Full report in the session transcript; summary + verification below.

## Verification of each point
- M1 Comparator/estimand changed after results → CORRECT in substance. A2 was written after v1 results were seen. Text called the
  "transfer worthwhile" rule "prespecified" → wrong wording. Fix: label zero-shot comparison and single-run estimand as
  post hoc (A2) throughout; report v1 primary analysis incl. its zero-shot comparison (posthoc.json: full 5% +0.036 NLST,
  −0.009 DLCS) next to A2; show k0–2 vs k3–9 agreement (posthoc_r2.json).
- M2 Annotation-source confound; conclusions lean on non-primary tiers; "as good as" on DLCS = equivalence from CIs with 0
  → CORRECT. Verified extra problem: 78 cross-source near-duplicate cancer annotations (same study, <15 mm, Sybil vs
  NLSTSeg on different series) and 152 cancer patients with lesions on 2–3 examinations; 745 malignant nodules = 347 cancer
  patients. Dedup in ~/paper_fm/nlst_prep.py was per series only. Size by source: benign LIDC median 4.9 mm; malignant LIDC
  14.7, NLSTSeg 13.9, Sybil 32.3 mm. Fix: patient-level NLST AUC (robust to duplicates), AUC within diameter strata,
  size-by-source table, explicit description; rewrite claims by tier; remove equivalence wording. Re-centering with a
  common method / source classifier: NOT done (needs new patch extraction) → limitation.
- M3 Design does not simulate a new site (no fine-tuning on DLCS) → VALID. Fix options: within-DLCS learning curve (GPU,
  design change, overlaps DLCS use in bài 3/4/8) → ASK USER; meanwhile narrow the claim ("sites whose data come from the
  same source as the training pool" / practical advice phrased as suggestion).
- M4 "Public model" is the authors' own small CNN; no established public model; FMCIB probe C fixed; no size strata →
  PARTLY. Wording fix: "a model pretrained on public ratings" (not "a public model"); size strata added; FMCIB C was
  fixed a priori (state); established public model (e.g. LUNA25 baselines/Sybil) → limitation / ask user.
- M5 Multiplicity; 0.02 margin; flag at CI 0.000; calibration; head stability contradiction → CORRECT. Fix: state no
  multiplicity correction and that the 212-patient result is borderline; justify margin as protocol choice, note it
  ignores scratch uncertainty; 3 decimals already – the "b" flag on 0.000 lower bound: show 4th decimal or drop flag
  (use strict >0 at 4 decimals); stability claim restricted to last-block/full; calibration → limitation.
- M6 Scratch not tuned → VALID limitation (same settings for all arms by protocol); state.
- Minor: abstract wording 212/530 → fix; text vs table rounding (paired mean differences) → add note; pathology
  hold-out reason → add (kept for a separate pathology analysis; avoids overlap) ; "19 to 268 s" checked in logs:
  min 19 s, max 268 s → correct, keep; 10−3 superscript renders OK in docx (^−3^) – check; log x-axis → state in captions;
  Fig 1 crossing arrows → redraw; weak BMEL refs → replaced Choi (CT denoising) with AlterNet-K (compact model);
  [9] year → 2023; NeurIPS/ICLR venues → fixed; tagged release at submission → todo.
