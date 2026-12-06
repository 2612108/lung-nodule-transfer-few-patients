# Bài 9 – blind mock review r3 (06/12/2026), new paper-reviewer agent, target BMEL. Recommendation: MAJOR REVISION
Manuscript: commit d990379.

## Verification
- M2 size baseline inconsistent → CORRECT and CRITICAL. Size baseline used the automatic diameter (largest sphere in
  −400 HU mask), which correlates only r=0.47 with the annotation diameter. Annotation diameter (diam_mm, used for strata)
  gives AUC 0.978 on held-out NLST (0.950 on the LIDC-protocol subset), above every model (zero-shot 0.866 nodule-level
  single checkpoint; best 0.927). On DLCS, annotated patient max diameter (dmax) gives 0.789 = best model (scratch 100%
  0.788) > zero-shot 0.762. → Held-out NLST is near size-separable (benign LIDC ~5 mm vs Sybil cancers ~32 mm); no model
  beats annotated size on either test set. Paper's core framing needs rethinking → ASK USER.
- M1 confounded primary set → CORRECT (now quantified by M2).
- M3 v1 prespecified result missing from Abstract → CORRECT.
- M4 absence of difference wording; 10–20 mm is a significant DECREASE vs zero-shot → CORRECT.
- M5 site scenario (DLCS within-site curve) → VALID (second time) → ASK USER.
- M6 zero-shot score (softmax) vs A1 decision (logit difference) differ → CORRECT, needs a sentence or harmonization.
- M7 calibration → limitation. M8 bootstrap replicates → can rerun strata with 2000.
- Number checks: patient-level "+0.024 to +0.033" are paired means (OK, clarify); last-block at 530 patient-level not
  significant → wording; full 530 flagged "a" vs "within 0.01 of scratch" → wording; abstract DLCS range wording;
  headR run 0.50 at 212 is the flipped run (flip gave 0.50 → was 0.496 before flip) → explain.
- "after review" remnants → remove. Peripheral BMEL citations → prune where possible.
