# Mock review r12 (paper-reviewer, model fable) — 07/12/2026 — MAJOR
Verified/actioned:
- Bootstrap p = 0 / Holm "<0.001" impossible with B = 10,000: TRUE → (b+1)/(B+1) correction (Eq. 8), Holm recomputed (smallest now 0.007).
- I3D "lowered with 100 to 400": patient bootstrap also excludes 0 at 800: TRUE → "100 to 800" (assert added).
- Abstract silent on discordant NLST result: TRUE → added sentence.
- Size ceiling: added Spearman correlation of patient scores with diameter (rises with n: scratch 0.27→0.68; fine-tuning up to 0.76; zero-shot 0.72) → Discussion "models may largely relearn size". src/analyze_sizecorr.py.
- Lung-RADS may use prior scans: added.
- ESM has no reference list: TRUE → added.
- Fig 3b light-gray cell undefined: TRUE → caption defines it.
- AUC abbreviation order in abstract fixed.
Claims checked and FALSE / not applicable:
- Equation letter-spacing: LibreOffice PDF rendering of OMML; Word renders normally (same as r10 check).
- "Head retraining, probe, Lung-RADS have no amendment number": they are labelled post hoc (internal review) in Methods; true that they lack numbers — wording kept.
Not done (larger work, needs decision): nested training-only tuning + L2-SP; ≥10 repeats; second valid target cohort; calibration/operating point; Sybil run unchanged; nodule-type/demographic subgroups; DLCS image examples (licence).
