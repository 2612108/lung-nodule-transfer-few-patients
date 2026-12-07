# Mock review r11 (paper-reviewer, model fable) — 07/12/2026 — MAJOR
Verified/actioned:
- Table S10 flag (scratch vs diameter 400, two-level upper −0.0003): TRUE bug (3-decimal threshold) → strict exclusion; text now "three".
- "315 post hoc runs" omitted A6: TRUE → 435 (head 75 + A4 75 + A5 165 + A6 75 + A7 45).
- Consent statement vs Fig 2: TRUE → states de-identified public LIDC-IDRI images.
- "no CNN improved on diameter (largest gain)" scope vs I3D +0.013: TRUE → "no primary arm".
- Unfavourable strata cells not reported: TRUE → Lung-RADS 2 last|all below diameter; LUNA25 scratch > diameter at >=15 mm added.
- LUNA25 source nominally > LIDC full at 100/400: TRUE → added.
- FMCIB probe adds to diameter omitted from abstract: TRUE → abstract states it; study labelled exploratory.
- Short-schedule asymmetry (scratch not rerun): TRUE → Amendment A7 (ba132dc), 45 runs: short schedule lowers scratch (−0.007 to −0.044), fine-tuning still beats it (+0.056 to +0.123). Table S9c, Fig 3b row.
- Figure parts 20 > 16: TRUE → Fig 2 reduced to 2×2 (total 15).
- Abbreviations CNN/FMCIB/I3D: TRUE → defined at first main-text use.
- LIDC validation split: clarified (623 train + 110 val = 733); source-model assignment (5r+f) mod 3 added.
- FMCIB probe rows moved from Table 2 to Table S8a (word budget).
Not done (stated as limitations): tuned recipe by nested CV, 10 repeats, Brock model (no covariates), calibration, demographic subgroups, DLCS images (licence CC BY-NC-ND: no DLCS images in figures).
