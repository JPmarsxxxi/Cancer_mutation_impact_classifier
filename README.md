# Cancer driver mutation classifier

Paste a DNA mutation, find out whether it probably drives cancer, and see the reasons behind the call.

Most mutations in a tumor are passengers: real damage, no consequence. A handful are drivers, the ones actually pushing the cancer to grow. Telling those two apart is the core problem in cancer genomics, and it is genuinely hard. This tool takes one mutation (a genomic position and a base change) and gives it a driver score plus a short "why," from a model trained on about 2.5 million mutations in the TCGA MC3 cohort.

I started from a notebook I had vibe-coded months earlier and barely understood. The point of this project was to turn it into something that actually runs as a live tool, and to keep the accuracy numbers honest while doing it, even when honest meant worse.

> Demo: _add your screen recording / gif here_
> <!-- ![demo](demo.gif) -->

## The short version

- The honest test accuracy is **0.61 PR-AUC**, up from 0.08 where I started. Every point of that is measured, not assumed.
- I caught myself cheating. One feature quietly leaked the answer and pushed the score to a fake 0.82. I tracked it down, proved it with a controlled test, and cut it. The real numbers are 0.56 before tuning and 0.61 after.
- I tried two clever-sounding ideas (AlphaMissense scores, and a "relative hotspot" feature) that both measured worse. Both got dropped.
- The one feature that actually moved the needle was recurrence: how often the exact mutation shows up across patients. Drivers repeat, passengers scatter. The published tools land on the same signal.

## Try it

The demo runs off the saved model and lookup tables, which are small and included. You need Python 3 and a few packages:

```
pip install fastapi uvicorn xgboost shap scikit-learn pandas pyarrow requests
python server.py
```

Open http://127.0.0.1:8000, type a variant or click an example, and hit the check mark. New variants get annotated by Ensembl VEP over the network; the built-in examples are cached and work offline.

Try BRAF V600E: `7 140753336 A T`. It comes back around 0.98, with recurrence and gene hotspot as the top reasons. That is the textbook driver, and the model gets it for the right reason rather than by luck.

## How it works

The main design idea is two separate worlds.

Training runs once, offline (`train.py`). It loads the cached mutations, labels them with OncoKB and a known driver-gene list, builds the features, and trains an XGBoost model. The split is grouped by gene, so no gene sits in both the training and test sets. That detail matters more than anything else here: it stops the model from memorizing "TP53 is a driver gene" and forces it to learn from the mutation itself. Training saves the model plus a feature spec that freezes exactly how each feature is built.

Serving runs per request (`server.py`, `annotate.py`, `predict.py`). A variant comes in, VEP annotates it (consequence, SIFT, PolyPhen, protein domains), the cohort-frequency features get looked up, and the model scores it. SHAP then reports which features pushed the score up, so every answer ships with its reasons.

The recurrence feature needed its own small feature store, because you cannot compute "how common is this mutation" from a single input. It needs the whole cohort. So it is computed once, offline, and shipped as a lookup table keyed by protein change (like `BRAF:600:E`). Keying on the protein change instead of the raw coordinate is what lets it survive the genome-build gap between the training data (GRCh37) and VEP (GRCh38).

## The honest results

| stage | test PR-AUC | note |
|---|---|---|
| starting notebook features | 0.077 | annotation features only |
| add recurrence + gene stats | 0.56 | the feature that mattered |
| hyperparameter tuning | 0.61 | ROC-AUC 0.975 |

What it does well: it flags known drivers (12 out of 12 famous ones in my spot check) and correctly ignores silent mutations (0 false positives out of 8).

Where it breaks: passenger mutations that sit inside cancer genes. It gets those wrong about two thirds of the time. The gene-level features tell it "this is a dangerous gene," and that prior drowns out the specific variant. This is a known-hard problem in the field, not something I forgot to handle. I built a targeted fix, measured it, watched it overfit, and cut it, so it is documented rather than swept away.

Why PR-AUC and not accuracy: only about 0.5% of mutations are drivers. On that kind of imbalance a model can score 99% accuracy by calling everything a passenger. PR-AUC measures how clean the top of the ranked list is, which is what matters when a user gets one answer.

## The part I'm proud of: catching my own leak

At one point the model jumped to 0.82 and I almost celebrated. Then it dropped back to 0.56 the moment I wired it into the real pipeline. Same model, same features. That gap is the interesting part.

The gene statistics had been computed on the labeled rows only, and labeling had quietly dropped the mutations OncoKB couldn't call. That drop is chosen by the label, so the feature had peeked at the answer. I built a controlled test (`measure_source.py`) that computed the features both ways and trained both. Flip that one knob: 0.82 versus 0.56, reproducing each number exactly. The honest version, the one serving can actually reproduce, is 0.56 (0.61 after tuning). The build log has the full story.

## There's also a survival-analysis side

The original notebook also links predicted driver burden to patient survival across 8,943 TCGA patients, and it contains my favorite teaching moment in the whole project. A naive Kaplan-Meier says more drivers means worse survival (log-rank p = 2e-26). After a Cox model adjusts for cancer type and age, the direction flips: each extra driver becomes slightly protective. The first analysis was confounded (pancreatic cancer both kills fast and carries a different mutation load), and the adjusted one recovers the real signal, which matches the known link between tumor mutational burden and immunotherapy response. Concordance index 0.756. See `classifier.ipynb`.

## How it compares to the real tools

The closest published tool is boostDM, from the same group whose driver-gene list I use. Same idea: gradient boosting on mutation features, SHAP for the explanations. It builds 736 specialist models, one per gene and tumor type; I build one generalist. CHASMplus is the accuracy leader, and its single most important feature is hotspot clustering, which is the same recurrence signal I arrived at on my own. So this is a from-scratch, simplified boostDM, which is a fair thing for a portfolio project to be.

One caveat on the numbers: you cannot line my 0.61 up against their scores directly. Different test sets, different label definitions, and mostly different metrics (they report ROC, which flatters imbalanced problems; I report the stricter PR-AUC). My ROC is 0.975, which sits in their range.

## Not for clinical use

This is a learning and portfolio project. It is trained on curated research labels, and it makes confident mistakes (see above). It is not a diagnostic tool and should not inform any decision about a real person.

---

## The technical detail

### Data

| Source | What | Format |
|---|---|---|
| TCGA MC3 PanCanAtlas | ~3.6M somatic mutations from 9,104 patients | gzipped MAF, ~750 MB |
| OncoKB byProteinChange | per-mutation oncogenicity calls | REST API |
| IntOGen Compendium of Cancer Genes (2024) | 633 curated driver genes | TSV |
| Ensembl VEP | per-variant consequence, SIFT, PolyPhen, domains | REST API |

### Labeling

Each mutation in a driver gene is queried against OncoKB. Oncogenic, Likely Oncogenic, and Resistance become `driver = 1`. Mutations in non-driver genes are auto-passengers. Likely Neutral calls, and low-impact mutations (silent, intronic, UTR) inside driver genes, are passengers too. The ambiguous cases, high-impact driver-gene mutations that OncoKB returns as Unknown or Inconclusive, are dropped rather than guessed. That leaves 22,784 drivers against 2.76M passengers, roughly 118 to 1, handled with `scale_pos_weight`. Collapsing to unique variants for the final model leaves about 2.52M variants at 0.47% drivers.

### Features

Sixteen features, none of which encode gene identity:

- Annotation (from VEP or the base change): Variant_Classification, Variant_Type, IMPACT, Consequence, SIFT (label and score), PolyPhen (label and score), substitution_type, indel_length, has_domain, is_transition.
- Cohort behavior (from the feature store): variant_recurrence, gene_mut_count, gene_truncating_frac, gene_hotspot_frac.

Deliberately excluded: gene identity and coordinates (leakage / used only for grouping and the recurrence key), the OncoKB call (that is the label), and the sequencing-run features from the first version (VAF, global allele frequency, caller count, read depth). Those last four came from the tumor's sequencing run, so a user could never supply them at prediction time. Training on them looked fine in cross-validation and then broke at serving, which is exactly the train/serve skew this project spends most of its time avoiding.

### Split

`GroupShuffleSplit` on `Hugo_Symbol`, on the deduplicated unique variants, with a runtime assertion that no gene appears on both sides:

```python
overlap = set(groups_train) & set(groups_test)
assert len(overlap) == 0, f'GENE LEAKAGE: {len(overlap)} genes in both splits'
```

This makes the evaluation harder and honest: the model has to generalize to driver genes it has never seen.

### Model and tuning

XGBoost with native categorical and missing-value handling, `scale_pos_weight` for the imbalance, PR-AUC as the early-stopping metric. Hyperparameters were random-searched on a held-out validation split only (`train.py tune`), and the test set was scored once, after picking the winner. The search preferred shallower, more regularized trees (`max_depth=4`, `min_child_weight=50`, subsample 0.8), which is the expected direction when you want a model to generalize across unseen genes. The notebook also compares against logistic regression and an FT-Transformer on matched data; XGBoost won on every metric, which is the usual outcome for small-feature-count, imbalanced tabular problems.

### Files

- `train.py` builds features, trains, tunes, and saves the model plus the feature spec.
- `features_store.py` builds and serves the recurrence and gene-stat lookup tables.
- `annotate.py` turns a variant into features via VEP and the feature store.
- `predict.py` scores a variant and produces the SHAP reasons.
- `server.py` plus `index.html` are the FastAPI backend and the hand-built front end.
- `check_known.py` is the driver-versus-passenger sanity sweep.
- `LEARNINGS.md` is the full build log: every problem, and how it was solved.

### Stack

Python, XGBoost, SHAP, scikit-learn, pandas, lifelines (for the survival piece). FastAPI backend, plain HTML, CSS and JavaScript on the front end with a generated-SVG background. Ensembl VEP for annotation. Data from TCGA MC3, OncoKB, and IntOGen.
