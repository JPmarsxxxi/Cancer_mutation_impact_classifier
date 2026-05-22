# Cancer Mutation Impact Classifier

End-to-end explainable ML pipeline that predicts whether a somatic mutation in a cancer genome is a *driver* (cancer-causing) or a *passenger* (along for the ride), then links predicted driver burden back to patient survival outcomes.

Built on real TCGA pan-cancer data — 2.78M somatic mutations across 9,104 patients and 33 cancer types — with per-mutation oncogenicity labels from OncoKB, gene-grouped cross-validation, gradient-boosted tree modeling, SHAP-based explanation, and Cox proportional-hazards survival regression.

## Headlines

- **Honest evaluation under gene-grouped CV** eliminates the standard "memorize gene name → predict driver" leakage trap. Test-set genes never appear in training.
- **Per-mutation OncoKB labels** under a positive-unlabeled scheme: ambiguous mutations are dropped rather than mis-labeled. 22,784 confidently-oncogenic mutations vs 2.76M confidently-non-driver.
- **XGBoost beats both Logistic Regression and FT-Transformer** in a controlled head-to-head on identical training data. Precision@100 of **41%** on the held-out 557K-mutation test set.
- **SHAP analysis** confirms the model relies on biologically meaningful features (Variant_Classification, PolyPhen, SIFT, VAF, mutational signature) with negligible influence from sequencing-quality artifacts.
- **Survival linkage on 8,943 patients** demonstrates the canonical *confounding flip* — naive log-rank p = 2e-26 reverses direction after Cox adjustment for cancer type, reproducing the documented relationship between mutational burden, MSI status, and immunotherapy response.

## Results

### Model comparison on the held-out test set (557K mutations, 4,252 genes)

|  | PR-AUC | ROC-AUC | precision@100 | in-driver-gene PR-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.081 | 0.900 | 21% | ~0.99 |
| **XGBoost (full data)** | **0.089** | **0.906** | **41%** | **0.997** |
| FT-Transformer (subsampled) | 0.080 | 0.897 | 24% | 0.997 |
| XGBoost (same subsample as FT) | 0.090 | 0.906 | 43% | 0.997 |

The headline PR-AUC looks modest because the full test set contains hundreds of thousands of mutations in non-cancer genes that are trivially passengers. Restricted to the 16,388 mutations actually in cancer-related genes — the subset where the driver-vs-passenger question is biologically live — **PR-AUC rises to 0.997**.

The FT-Transformer comparison is run on the **same 95K-row balanced training subset** to isolate the effect of model class from data volume. Even with identical data and proper class-imbalance handling, XGBoost outperformed FT-Transformer on every metric — empirically reproducing the published consensus that gradient boosting tends to win on small-feature-count, class-imbalanced tabular problems with strong feature interactions.

### SHAP explainability

The model's decisions are driven by biologically meaningful features:

![SHAP beeswarm](figures/shap_beeswarm.png)

| Feature | Mean \|SHAP\| | Biological meaning |
|---|---|---|
| Variant_Classification | 1.48 | Mutation type (Missense / Nonsense / Frame_Shift / Silent / ...) |
| PolyPhen_score | 0.65 | Predicted damage from a single amino-acid swap (structure + conservation) |
| SIFT_score | 0.19 | Predicted damage from cross-species conservation alone |
| VAF | 0.13 | Clonal fraction — drivers tend to be more clonal |
| substitution_type | 0.10 | Mutational signature (UV → C>T, smoking → C>A, APOBEC → C>T at TCN) |
| has_domain | 0.03 | Mutation inside an annotated protein domain |
| IMPACT | 0.0004 | Coarse HIGH/MODERATE/LOW bucket — redundant with the others |
| NCALLERS, t_depth, GMAF | < 0.02 | Sequencing-quality features — correctly ignored |

The per-category breakdown of `Variant_Classification` matches biology textbook-perfectly:

![Variant_Classification SHAP](figures/shap_cat_Variant_Classification.png)

Truncating mutations (Nonsense, Frame_Shift_Ins, Frame_Shift_Del) push toward driver with SHAP ~+0.9 each. Non-coding categories (Silent, Intron, 5'Flank, RNA) push toward passenger with SHAP ~-3.1.

### Survival linkage

Predicted-driver burden is strongly associated with overall survival across the 8,943 TCGA patients with linked clinical data:

![KM driver burden](figures/km_driver_burden.png)

**Kaplan-Meier (3-way log-rank): χ² = 118.3, p = 2.01e-26.** Patients with 0-1 drivers have median survival of 10.5 years; patients with ≥4 drivers, 6.6 years.

**But the direction reverses after Cox adjustment.** The pan-cancer KM is confounded by cancer type — pancreatic cancer kills fast, thyroid almost never, and they have very different baseline mutation counts. Fitting a Cox proportional-hazards model with cancer type and age as covariates:

```
Cox model:
  patients fit:           8,943
  concordance index:      0.756

n_driver hazard ratio:    0.984 per additional driver
  95% CI:                 [0.972, 0.997]
  p-value:                0.016

age:    HR = 1.024 per year (p ~ 1e-48)
GBM:    HR = 7.03 vs reference cancer type
PAAD:   HR = 3.23
PRAD:   HR = 0.13
THCA:   HR = 0.18
```

After adjustment, each additional driver mutation confers a **small protective effect** — consistent with the well-documented association between *tumor mutational burden*, *microsatellite instability*, and *improved response to immunotherapy* across cancer types. The naive analysis was confounded; the rigorous one recovers the real biological signal.

The Cox model's cancer-type hazard ranking is biologically calibrated: the highest-hazard cancers in the model (GBM, mesothelioma, pancreatic, esophageal, stomach) are exactly the clinically worst cancers; the lowest-hazard (prostate, thyroid, testicular) are the most treatable. Concordance index 0.756 indicates the model correctly orders ~76% of patient survival pairs.

## Methodology highlights

### Data sources

| Source | What | Format |
|---|---|---|
| TCGA MC3 PanCanAtlas | 3.6M somatic mutations from 9,104 patients | gzipped MAF, 753 MB |
| OncoKB byProteinChange API | Per-mutation oncogenicity calls | REST API, batches of 200 |
| IntOGen Compendium of Cancer Genes (2024) | 633 curated cancer driver genes | TSV |
| TCGA-CDR (Liu et al. 2018) | Standardized clinical/survival for 11,160 patients | xlsx |

### Labeling — Tier 3 with low-impact override

Each mutation in an IntOGen driver gene was queried against OncoKB's `byProteinChange` endpoint. The resulting `oncogenic` field maps to the binary label as follows:

- OncoKB **Oncogenic / Likely Oncogenic / Resistance** → `driver = 1`
- Mutation in a **non-driver gene** → `driver = 0` (auto-passenger; OncoKB would not curate it)
- OncoKB **Likely Neutral** → `driver = 0`
- **Low-impact mutation (silent, intronic, UTR) in a driver gene** → `driver = 0` (override — these are biologically passengers even when OncoKB has no opinion)
- OncoKB **Unknown / Inconclusive** in a high-impact driver-gene mutation → **DROPPED** (positive-unlabeled approach)

This yielded 22,784 drivers vs 2,760,266 passengers — a class imbalance of ~118:1 that is biologically realistic and was handled at training via `scale_pos_weight` (XGBoost) and balanced subsampling (FT-Transformer).

### Feature engineering

16 features total (7 categorical, 9 numeric), all derivable from the MAF columns without leaking gene identity:

| Feature | Type | Source / Why |
|---|---|---|
| Variant_Classification | cat | Missense / Nonsense / Frame_Shift / etc. |
| Variant_Type | cat | SNP / INS / DEL |
| IMPACT | cat | Ensembl HIGH/MODERATE/LOW/MODIFIER |
| Consequence | cat | Fine-grained Ensembl effect term |
| SIFT_label, SIFT_score | cat + num | SIFT damage prediction (lower = worse) |
| PolyPhen_label, PolyPhen_score | cat + num | PolyPhen damage prediction (higher = worse) |
| substitution_type | cat | Pyrimidine-normalized DNA change (C>T, etc.). Captures mutational signature. |
| VAF | num | Variant allele frequency = `t_alt_count / t_depth`. Clonal fraction. |
| GMAF_num | num | Global population minor allele frequency (rare = more likely somatic) |
| NCALLERS | num | How many of MC3's seven mutation callers agreed |
| t_depth | num | Tumor sequencing depth |
| indel_length | num | Signed insertion/deletion length (0 for SNPs) |
| has_domain | num (0/1) | Mutation lies inside an annotated protein domain |
| is_transition | num (0/1) | A↔G or C↔T vs cross-type transversion |

Explicitly **excluded** to prevent leakage: `Hugo_Symbol` (gene identity — used only for grouping), `Chromosome`, `Start_Position`, `HGVSp_Short`, `Tumor_Sample_Barcode`, `oncogenic` (label leak), `CLIN_SIG` (too close to label).

### Train/test split — gene-grouped, with a hard assertion

The labels are largely gene-level (a mutation's driver status is heavily determined by whether its gene is a known cancer gene). Random row-level splits would let the model memorize "this is a TP53 mutation → driver" without learning generalizable features. Instead, splits use `GroupShuffleSplit` with `Hugo_Symbol` as the group, and the notebook asserts at runtime that no gene appears in both train and test:

```python
overlap = set(groups_train.unique()) & set(groups_test.unique())
assert len(overlap) == 0, f'GENE LEAKAGE: {len(overlap)} genes in both splits'
```

This makes the evaluation honest at the cost of making the problem genuinely harder — the model must generalize to driver genes it has never seen.

### Models

1. **Logistic Regression** (sklearn) with `class_weight='balanced'`, one-hot encoded categoricals, RobustScaler-normalized numerics. The baseline.
2. **XGBoost** with native categorical support, `scale_pos_weight` for imbalance, early stopping on validation PR-AUC. The winning model.
3. **FT-Transformer** via `pytorch_tabular` on GPU. Compared honestly on the same 95K-row balanced subset XGBoost was retrained on. Lost on every metric.

## Honest limitations

- **Missense mutations are hard.** A missense in a driver gene can be either a driver (specific hotspot like *KRAS* G12D) or a passenger (random position with no functional consequence). Distinguishing them requires position-level information that we deliberately withheld to prevent gene-identity leakage. PR-AUC on missense-only is 0.012 vs 0.15 on frameshifts. A v2 would encode protein position relative to functional domains in a leakage-safe way.
- **Splice-site labeling artifact.** Splice-site mutations biologically are often drivers (they disrupt RNA splicing), but most don't have a clean `HGVSp_Short` string so OncoKB returns "Unknown" → they get dropped from training. Surviving splice-site rows in the training set are dominated by passengers from non-driver genes, so the model learns to push them toward passenger (SHAP = -3.15). A v2 would handle splice mutations with a dedicated rule (e.g., "splice-site in tumor suppressor → driver").
- **Pan-cancer mixing.** The Cox model adjusts for cancer type categorically, but does not model interactions between driver burden and cancer type. The MSI/hypermutator effect is real but masked by the simple adjustment.
- **OncoKB coverage.** OncoKB curates ~700 cancer-related genes; most TCGA mutations in non-curated genes are auto-labeled passenger. This is defensible (a mutation in a never-implicated gene is almost certainly not a driver) but does introduce label noise for any genuinely-driver mutations in genes OncoKB hasn't yet recognized.

## How to reproduce

### 1. Setup

```
git clone <this-repo>
cd Cancer_mutation_impact_classifier
pip install -r requirements.txt
```

### 2. Get an OncoKB token

Register a free academic account at <https://www.oncokb.org/account/register>. Auto-approval is usually within minutes. From your account settings, copy the API token and save it to a file called `.oncokb_token` in the project root:

```
echo "your-token-here" > .oncokb_token
```

The token is gitignored.

### 3. Run the notebook

Open `classifier.ipynb` in Jupyter and run cells top-to-bottom. First-run downloads:

- IntOGen drivers zip (~1 MB)
- TCGA MC3 PUBLIC MAF (~750 MB — takes 1-3 minutes on a normal connection)
- TCGA-CDR clinical xlsx (~2 MB)

Total first-run wall-clock is roughly **30 minutes**, dominated by the OncoKB API annotation pass (~7 min) and XGBoost / FT-Transformer training. Subsequent runs reload from parquet caches in seconds.

A discrete GPU is helpful for the FT-Transformer comparison but not required — the gradient-boosting models train entirely on CPU.

## Files

- `classifier.ipynb` — main analysis notebook, ~25 cells from raw download through Cox regression.
- `requirements.txt` — pinned Python dependencies.
- `figures/` — saved plots used in this README.
- `data/` — downloaded data + parquet caches (gitignored, recreated on first run).
- `.oncokb_token` — your OncoKB API token (gitignored, you create it).

## Stack

`pandas`, `scikit-learn`, `xgboost`, `shap`, `lifelines`, `pytorch`, `pytorch-tabular`, `matplotlib`. Built with the cell-by-cell teaching-and-iterating workflow.
