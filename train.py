"""Training world: rebuild features from cached data, train XGBoost, save the model.

Runs offline, rarely. Loads the cached parquet files in data/ so it finishes in
about a minute with no downloads and no OncoKB token. Ends by saving two files that
the serving world consumes: saved_models/xgb_driver.json and feature_spec.json.

Built in two parts:
  Part 1 (prepare) -- load cache, rebuild the 16 features, gene-grouped split.
  Part 2 (produce) -- train XGBoost, save the brain + the feature spec.
"""

from pathlib import Path
import numpy as np
import pandas as pd

import features_store

DATA_DIR = Path('data')

# --- feature definitions (notebook cell 12) -------------------------------
CAT_FEATURES = ['Variant_Classification', 'Variant_Type', 'IMPACT', 'Consequence',
                'SIFT_label', 'PolyPhen_label', 'substitution_type']
# Only features available at serving time. VAF/GMAF_num/NCALLERS/t_depth are
# sequencing-run facts a user can't supply -- training on them guarantees
# train/serve skew (the audit showed they inflate serving scores by up to +0.36),
# so they are deliberately excluded.
NUM_FEATURES = ['SIFT_score', 'PolyPhen_score', 'indel_length', 'has_domain', 'is_transition']
# behavior features come from the offline feature store (recurrence + gene stats).
# they carry the hotspot signal that lifts PR-AUC from ~0.08 to ~0.82; served by
# lookup, so training and serving read the SAME precomputed tables (no skew).
NUM_FEATURES += features_store.BEHAVIOR_FEATURES
FEATURES = CAT_FEATURES + NUM_FEATURES

# --- deployed hyperparameters -------------------------------------------------
# The single place the model's knobs live. `tune()` random-searches these on the
# VALIDATION split and prints a winner; promote it by pasting the printed dict
# here and rerunning `python train.py`. Test is never used to pick these.
PARAMS = dict(
    n_estimators=800, learning_rate=0.05, max_depth=4,
    min_child_weight=50, subsample=0.8, colsample_bytree=0.8, spw_mult=0.5,
)
# knobs that never change (native categorical/missing handling, PR-AUC early stop)
FIXED = dict(enable_categorical=True, eval_metric='aucpr',
             early_stopping_rounds=20, n_jobs=-1, random_state=42)


def _build(params, spw):
    """XGBClassifier from a params dict; spw_mult scales the imbalance weight."""
    from xgboost import XGBClassifier
    p = dict(params)
    mult = p.pop('spw_mult', 1.0)
    return XGBClassifier(**p, scale_pos_weight=spw * mult, **FIXED)


def load_driver_genes():
    """Known cancer driver genes from IntOGen (notebook cell 3)."""
    drivers = pd.read_csv(
        DATA_DIR / 'intogen' / '2024-06-18_IntOGen-Drivers' / 'Compendium_Cancer_Genes.tsv',
        sep='\t',
    )
    return set(drivers.loc[drivers['IS_DRIVER'], 'SYMBOL'].unique())


def label_mutations(mutations, driver_genes):
    """Attach OncoKB labels and apply the driver=1/0 rules (notebook cell 7)."""
    oncokb = pd.read_parquet(DATA_DIR / 'oncokb_lookup.parquet')
    oncokb['Hugo_Symbol'] = oncokb['Hugo_Symbol'].astype(str)

    mutations['alteration'] = mutations['HGVSp_Short'].astype(str).str.removeprefix('p.')
    mutations = mutations.merge(
        oncokb[['Hugo_Symbol', 'alteration', 'oncogenic']],
        on=['Hugo_Symbol', 'alteration'], how='left',
    )

    driver_calls = {'Oncogenic', 'Likely Oncogenic', 'Resistance'}
    neutral_calls = {'Likely Neutral'}
    in_dg = mutations['Hugo_Symbol'].isin(driver_genes)
    low_impact = mutations['IMPACT'].isin(['LOW', 'MODIFIER'])

    mutations['driver'] = pd.NA
    mutations.loc[~in_dg, 'driver'] = 0
    mutations.loc[in_dg & low_impact, 'driver'] = 0
    mutations.loc[mutations['oncogenic'].isin(neutral_calls), 'driver'] = 0
    mutations.loc[mutations['oncogenic'].isin(driver_calls), 'driver'] = 1

    mutations = mutations.dropna(subset=['driver']).reset_index(drop=True)
    mutations['driver'] = mutations['driver'].astype(int)
    return mutations


def build_features(mutations):
    """Parse and engineer the 16 features (notebook cells 8 + 11)."""
    # cell 8: split SIFT/PolyPhen into label + score, derive VAF and GMAF
    sift_x = mutations['SIFT'].astype(str).str.extract(r'^(\w+)\(([\d.]+)\)$')
    # collapse SIFT's confidence suffix: deleterious_low_confidence -> deleterious.
    # the _low_confidence tag drifts between VEP versions and otherwise causes
    # train/serve skew (same mutation, different category, very different score).
    mutations['SIFT_label'] = sift_x[0].str.replace('_low_confidence', '', regex=False)
    mutations['SIFT_score'] = pd.to_numeric(sift_x[1], errors='coerce')

    poly_x = mutations['PolyPhen'].astype(str).str.extract(r'^(\w+)\(([\d.]+)\)$')
    mutations['PolyPhen_label'] = poly_x[0]
    mutations['PolyPhen_score'] = pd.to_numeric(poly_x[1], errors='coerce')

    mutations['VAF'] = (
        mutations['t_alt_count'].astype(float)
        / mutations['t_depth'].astype(float).replace(0, np.nan)
    )
    mutations['GMAF_num'] = pd.to_numeric(
        mutations['GMAF'].astype(str).str.extract(r'([\d.]+)$')[0], errors='coerce',
    )

    # cell 11: indel length, substitution signature, transition flag, domain flag
    ref = mutations['Reference_Allele'].astype(str)
    alt = mutations['Tumor_Seq_Allele2'].astype(str)
    ref_len = ref.str.len().where(ref != '-', 0)
    alt_len = alt.str.len().where(alt != '-', 0)
    mutations['indel_length'] = (alt_len - ref_len).astype('int16')

    bases = ['A', 'C', 'G', 'T']
    is_snp = ref.isin(bases) & alt.isin(bases) & (ref != alt)
    comp = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
    flip = ref.isin(['A', 'G'])
    ref_norm = ref.where(~flip, ref.map(comp))
    alt_norm = alt.where(~flip, alt.map(comp))
    mutations['substitution_type'] = (ref_norm + '>' + alt_norm).where(is_snp)

    mutations['is_transition'] = ((ref + alt).isin(['AG', 'GA', 'CT', 'TC'])).astype('int8')
    dom = mutations['DOMAINS'].astype(str)
    mutations['has_domain'] = (~dom.isin(['.', '', 'nan'])).astype('int8')
    return mutations


def gene_grouped_split(mutations):
    """Split so no gene is in both train and test (notebook cell 9)."""
    from sklearn.model_selection import GroupShuffleSplit

    X = mutations[FEATURES]
    y = mutations['driver']
    groups = mutations['Hugo_Symbol']

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    overlap = set(groups.iloc[train_idx].unique()) & set(groups.iloc[test_idx].unique())
    assert len(overlap) == 0, f'GENE LEAKAGE: {len(overlap)} genes in both splits'
    return train_idx, test_idx


def prepare():
    driver_genes = load_driver_genes()
    print(f'driver genes: {len(driver_genes):,}')

    mutations = pd.read_parquet(DATA_DIR / 'mutations.parquet')
    print(f'cached mutations: {len(mutations):,}')

    mutations = label_mutations(mutations, driver_genes)
    print(f'labeled rows: {len(mutations):,}   '
          f'drivers: {(mutations["driver"]==1).sum():,}   '
          f'positive fraction: {(mutations["driver"]==1).mean():.4%}')

    mutations = build_features(mutations)

    # join the offline behavior features (recurrence = full-cohort count, gene stats)
    mutations = features_store.add_behavior_columns(mutations)

    # classify VARIANTS, not patient-rows: collapse duplicate variants so recurrent
    # hotspots aren't counted hundreds of times (which inflates the metric) and so
    # identical rows can't straddle the train/test split.
    key = features_store._keys(mutations)
    before = len(mutations)
    mutations = mutations.loc[~key.duplicated()].reset_index(drop=True)
    print(f'unique variants: {len(mutations):,} (from {before:,} rows)')

    train_idx, test_idx = gene_grouped_split(mutations)

    y = mutations['driver']
    print(f'train: {len(train_idx):,} rows ({y.iloc[train_idx].mean():.3%} drivers)')
    print(f'test:  {len(test_idx):,} rows ({y.iloc[test_idx].mean():.3%} drivers)')
    print(f'gene overlap: 0 (asserted)')
    return mutations, train_idx, test_idx


def _matrices():
    """Shared setup: encode categoricals, carve train/val/test, compute spw.

    Used by both produce() (final model) and tune() (search), so both see the
    exact same splits -- a tuned winner is comparable to the deployed model.
    """
    from sklearn.model_selection import GroupShuffleSplit

    mutations, train_idx, test_idx = prepare()
    X = mutations[FEATURES].copy()
    y = mutations['driver']
    groups = mutations['Hugo_Symbol']

    # Freeze each categorical's universe from the TRAINING split so the
    # category->code mapping is deterministic and reproducible at serving.
    cat_categories = {}
    for c in CAT_FEATURES:
        cats = X.iloc[train_idx][c].astype('category').cat.categories.tolist()
        cat_categories[c] = cats
        X[c] = pd.Categorical(X[c], categories=cats)

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    # validation split for early stopping AND tuning, grouped by gene
    val_split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_sub, val = next(val_split.split(X_train, y_train, groups_train))
    d = dict(
        X_tr=X_train.iloc[tr_sub], y_tr=y_train.iloc[tr_sub],
        X_val=X_train.iloc[val], y_val=y_train.iloc[val],
        X_test=X_test, y_test=y_test, cat_categories=cat_categories,
    )
    d['spw'] = (d['y_tr'] == 0).sum() / max((d['y_tr'] == 1).sum(), 1)
    return d


def produce():
    """Part 2: train XGBoost with PARAMS and save the brain + the serving contract."""
    import json
    from sklearn.metrics import average_precision_score, roc_auc_score

    d = _matrices()
    model = _build(PARAMS, d['spw'])
    model.fit(d['X_tr'], d['y_tr'], eval_set=[(d['X_val'], d['y_val'])], verbose=False)

    y_score = model.predict_proba(d['X_test'])[:, 1]
    print(f'\nbest_iteration: {model.best_iteration}')
    print(f'test PR-AUC:  {average_precision_score(d["y_test"], y_score):.4f}  (expect ~0.61)')
    print(f'test ROC-AUC: {roc_auc_score(d["y_test"], y_score):.4f}  (expect ~0.975)')

    Path('saved_models').mkdir(exist_ok=True)
    model.save_model('saved_models/xgb_driver.json')

    spec = {
        'features': FEATURES,
        'cat_features': CAT_FEATURES,
        'num_features': NUM_FEATURES,
        'cat_categories': d['cat_categories'],
        'note': 'missing values handled natively by XGBoost; no imputation needed',
    }
    with open('feature_spec.json', 'w') as f:
        json.dump(spec, f, indent=2)
    print('\nsaved: saved_models/xgb_driver.json')
    print('saved: feature_spec.json')


def tune(n_iter=20):
    """Random-search hyperparameters, scoring on VALIDATION only (test untouched).

    Prints each trial, the current-PARAMS baseline for reference, and the winning
    dict ready to paste into PARAMS. Promotion is manual so the change is visible.
    """
    import random
    from sklearn.metrics import average_precision_score

    d = _matrices()
    space = dict(
        max_depth=[4, 5, 6, 8, 10],
        learning_rate=[0.02, 0.05, 0.1, 0.2],
        min_child_weight=[1, 5, 20, 50],
        subsample=[0.7, 0.8, 1.0],
        colsample_bytree=[0.7, 0.8, 1.0],
        spw_mult=[0.5, 1.0, 2.0],
    )

    def val_pr(params):
        m = _build(params, d['spw'])
        m.fit(d['X_tr'], d['y_tr'], eval_set=[(d['X_val'], d['y_val'])], verbose=False)
        score = average_precision_score(d['y_val'], m.predict_proba(d['X_val'])[:, 1])
        return score, m.best_iteration

    base_score, _ = val_pr(PARAMS)
    print(f'\ncurrent PARAMS  val PR-AUC {base_score:.4f}  (beat this)\n')

    rng = random.Random(42)
    best = (base_score, dict(PARAMS), PARAMS['n_estimators'])
    for i in range(1, n_iter + 1):
        p = {k: rng.choice(v) for k, v in space.items()}
        p['n_estimators'] = 800   # large cap; early stopping trims it
        score, it = val_pr(p)
        tag = ''
        if score > best[0]:
            best = (score, p, it)
            tag = '  <-- best'
        print(f'[{i:2d}/{n_iter}] val {score:.4f}  d{p["max_depth"]} lr{p["learning_rate"]} '
              f'mcw{p["min_child_weight"]} ss{p["subsample"]} cs{p["colsample_bytree"]} '
              f'spwx{p["spw_mult"]} it{it}{tag}')

    bv, bp, _ = best
    print(f'\nBEST val PR-AUC {bv:.4f}  (current {base_score:.4f}, gain {bv - base_score:+.4f})')
    if bp is PARAMS or bv <= base_score:
        print('no config beat the current PARAMS -- keep them.')
        return
    print('promote by pasting into PARAMS, then run `python train.py`:')
    print('PARAMS = dict(')
    for k in ['n_estimators', 'learning_rate', 'max_depth', 'min_child_weight',
              'subsample', 'colsample_bytree', 'spw_mult']:
        print(f'    {k}={bp[k]!r},')
    print(')')
    print('\n(no test PR-AUC here by design -- test is scored once, by produce())')


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'tune':
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        tune(n)
    else:
        produce()

