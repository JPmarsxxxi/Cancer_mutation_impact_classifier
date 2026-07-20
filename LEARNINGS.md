# Build Log — Problems & Fixes

Chronological log of issues hit while turning the notebook into a live tool, and
how each was solved. For later reference.

### 1. Notebook `xgb_bal` bug
- **Problem:** cell 19 (SHAP) used `xgb_bal`, which was never trained → crash on fresh run.
- **Fix:** didn't patch it. Rebuilt training as a clean `train.py` that saves the model
  explicitly, so the bug never carries over.

### 2. Separating training from serving
- **Problem:** a notebook mixes 30-min training with prediction; a user can't wait.
- **Fix:** `train.py` (offline, once) saves the model + `feature_spec.json`. Serving loads
  those and predicts in <1s. The spec freezes the category→code mapping (anti-skew contract).

### 3. Input format
- **Problem:** users know `KRAS G12D` (protein); VEP only reliably takes genomic coords.
- **Fix:** chose genomic-first (`chrom pos ref alt`) to get the pipeline working; friendly
  protein input deferred.

### 4. VEP transient errors (500/503)
- **Problem:** Ensembl's public API returns 500/503 under load → crash.
- **Fix:** retry loop with exponential backoff on those status codes.

### 5. VEP timeout crash
- **Problem:** a read timeout is a Python *exception*, not a status code — it flew past the
  retry loop and crashed.
- **Lesson:** robustness needs to handle BOTH "server answered with an error" (status codes)
  AND "call never finished" (timeouts/dropped connections).
- **Fix:** catch `requests.RequestException` in the retry loop too.

### 6. PolyPhen missing (KRAS G12D)
- **Problem:** VEP returned no PolyPhen for KRAS's canonical transcript.
- **Key insight:** this was NOT a failure — HTTP 200, data came back, the value genuinely
  doesn't exist. Retrying is pointless; missing data ≠ a failed request.
- **Fix:** accept it missing (XGBoost handles missing natively); documented.

### 7. Same mutation, very different score (BRAF 0.270 via VEP vs 0.902 via MAF)
- **Problem:** train/serve skew — serving fed the model different features than training.
- **Diagnosis:** ablated features one by one from the MAF vector. Culprit was **`SIFT_label`**:
  MAF said `deleterious`, today's VEP said `deleterious_low_confidence` → a *categorical* flip
  that jumped the model to a different branch (0.902 → 0.497 alone).
- **Fix:** collapse the `_low_confidence` suffix in BOTH `train.py` and `annotate.py`, retrain.
- **Lesson:** categorical skew = cliff; numeric skew = ripple.

### 8. Genome build mismatch
- **Problem:** training MAF is GRCh37; the VEP endpoint defaults to GRCh38 → different
  coordinates for the same variant.
- **Fix:** the audit queries the GRCh37 endpoint so it compares the *same* variant. (Serving
  still assumes GRCh38 input — noted as a design constraint.)

### 9. "This is all hardcoded to one case"
- **Problem:** stripping the SIFT suffix fixes one symptom, not the class of skew.
- **Fix:** (a) moved feature-building into ONE shared function used by serving and the audit
  ("same code in both worlds"); (b) built `audit_skew.py` to detect ALL skews systematically
  — per-feature skew% + unknown-category flags + end-to-end score delta.
- **Result:** all categorical skew now 0%; only benign numeric drift + by-design missing
  sequencing features remain.

### 10. VEP unreliability
- **Problem:** the tool is hostage to a flaky external API.
- **Fix:** disk cache keyed by `chrom:pos:ref:alt`. Variants are immutable, so responses are
  safe to cache forever (for a fixed VEP version) — known mutations work even when Ensembl is down.
- **Production note:** the real cure is self-hosting VEP on a pinned version and annotating
  training + serving from the same source (a feature store), which removes the drift class entirely.

### 11. AlphaMissense didn't help (a measured negative result)
- **Idea:** add AlphaMissense pathogenicity as a feature to raise accuracy.
- **Result:** ROC-AUC up (+0.03) but PR-AUC *down* (-5.6%). Dropped it.
- **Why:** AlphaMissense scores "does this break the protein?" (pathogenicity), not "does this
  cause cancer?" (driver). It pulls damaging *passengers* up the ranking — helps overall order
  (ROC) but dirties the top of the list (PR), which is what our tool shows a user.
- **Lesson:** feeding a strong feature doesn't help if it answers a slightly different question.
  Measure the lift before building the serving integration.

### 12. Recurrence: the feature that actually moved the needle (0.08 -> 0.56)
- **Insight:** a driver mutation *recurs* across patients (positive selection); a passenger is
  scattered. "How many tumors carry this exact variant?" is the biological definition of a driver.
- **Interaction, not a single feature:** recurrence alone barely helped (0.10); it only exploded
  to high PR-AUC when combined with gene-level normalizers (`gene_mut_count`, `gene_hotspot_frac`)
  that tell the model "is 5 hits a lot *for this gene*?" Neither piece works alone.
- **Production concept -- the feature store:** recurrence can't be computed from a single input
  variant (needs the whole cohort). So compute it ONCE offline, save a lookup table
  (`variant_recurrence.parquet`, `gene_stats.parquet`), and look it up per request at serving.
  Same tables feed training and serving => no skew. Ship only recurrence>=2 (singletons default
  to 1) and match that cold-start default in both worlds.
- **External validation:** boostDM (IntOGen) and CHASMplus independently rank
  hotspot/recurrence clustering as their top signal. We rediscovered the field's main lever.

### 13. The 0.82 mirage -- a leak we caught before shipping
- **Problem:** an experiment showed PR-AUC 0.82; the production pipeline gave 0.56. Same features,
  same model. Which is real?
- **Diagnosis (`measure_source.py`):** a controlled A/B changing ONLY how gene stats were counted.
  The 0.82 version computed them over the *labeled* rows -- which had ambiguous cancer-gene
  hotspots dropped *because their label was undecided*. That filter uses the label, then the
  feature predicts the label = circular leak. Flipping just that knob reproduced 0.82 vs 0.56 exactly.
- **What was dropped:** 114k mutations (3.9%), 100% in cancer genes, all mod/high impact, OncoKB
  "Unknown" -- the genuinely uncertain ones, concentrated in big passenger-heavy genes (KMT2C, FAT4...).
- **Fix:** the feature store computes gene stats over the FULL cohort (no label filter) -- the only
  version serving can reproduce. 0.56 is the honest number.
- **Lesson:** if building a feature requires reading labels (even indirectly, via a label-based row
  filter), it will inflate CV and collapse in production. Same family as the SIFT skew: the honest
  test is "can serving reproduce this feature without knowing the answer?"

### 14. Hyperparameter tuning (0.56 -> 0.61), done without leaking
- **Before:** we'd used one fixed param set inherited from the notebook + early stopping only.
- **Method (`train.py tune`):** random search over depth/lr/min_child_weight/subsample/colsample/
  imbalance-weight, each scored on the VALIDATION split only. Test touched once, by `produce()`,
  after manually promoting the winner into `PARAMS`. Scoring configs on test would re-introduce a leak.
- **Result:** the search favored *shallower, more regularized* trees (d4, mcw50, subsample 0.8) --
  the default d6/mcw1 was mildly overfitting the training genes. Honest test PR-AUC 0.56 -> 0.61,
  ROC-AUC 0.86 -> 0.975.
- **Lesson:** features move mountains, hyperparameters move hills -- but the hill was real here, and
  the regularization direction matched the project's whole theme (generalize to unseen genes).

### 15. Wiring recurrence into serving without the genome-build trap
- **Problem:** the recurrence lookup was keyed by genomic coords `chrom:pos:ref:alt` from the MAF
  (GRCh37), but serving gets GRCh38 coords from VEP. Same mutation, different coords -> the lookup
  would silently MISS and default every hotspot to recurrence 1. A confident wrong answer, worse
  than a null.
- **Fix:** key recurrence on the PROTEIN change `gene:pos:alt_aa` (e.g. BRAF:600:E) instead. Protein
  changes are build-independent and are the true unit of a hotspot. Training parses it from
  `HGVSp_Short`; serving builds the identical key from VEP's `protein_start` + `amino_acids` ('V/E'
  -> 'E'). Gene stats were already gene-symbol-keyed, so build-safe already.
- **Verified:** BRAF V600E entered as GRCh38 coords returned recurrence 549 (the cohort max), driver
  score 0.976, with the hotspot/recurrence features as the top SHAP reasons. Accuracy held (0.613).
- **Lesson:** any cross-source key must be build/version-independent. Prefer a biological identity
  (protein change) over a coordinate when the two sides of the pipeline live in different builds.

### 16. Error analysis: false positives on passengers inside cancer genes
- **Finding (`check_known.py` sweep):** perfect on the easy cases -- known drivers 12/12 flagged
  (median 0.97), silent passengers 0/8 -- but 8/12 false positives on real NON-driver mutations
  that sit inside cancer genes (e.g. non-V600 BRAF variants scored 0.85-0.93).
- **Cause:** `gene_hotspot_frac`/`gene_truncating_frac` are gene CONSTANTS (same for every variant
  in the gene). For a hotspot-heavy oncogene the model reads "dangerous gene -> driver" and that
  prior overrides the low `variant_recurrence` of the specific passenger. It learned "which gene"
  too strongly, "is THIS variant recurrent" too weakly. This is the known hard problem: telling
  passenger from driver WITHIN a cancer gene, and it's what caps PR-AUC at 0.61.
- **Attempted fix -- REJECTED:** added `recurrence_rel = variant_recurrence / gene_max_recurrence`
  ("is this the gene's dominant hotspot?"). It OVERFIT: best_iteration crashed 81->6, drivers
  collapsed to ~0.50, PR-AUC fell 0.61->0.54. The apparent drop in false positives was a mirage --
  every score compressed toward 0.5. The ratio is gene-specific so it doesn't transfer across
  held-out genes.
- **Lesson:** a smarter-looking feature can generalize WORSE. best_iteration crashing is a red flag
  for a feature that overfits. The passenger-in-cancer-gene error is an inherent tradeoff of the
  gene-level features that also provide most of the accuracy -- documented as a known limitation.
