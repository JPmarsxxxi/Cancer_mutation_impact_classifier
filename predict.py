"""Boxes 3 + 4: score a mutation with the trained model and explain the score.

Loads the brain (saved_models/xgb_driver.json) and the serving contract
(feature_spec.json) once, then for each mutation:
  - rebuilds the 16-feature row using the spec's frozen category universe
    (so category->code matches training exactly -- the anti-skew step)
  - runs XGBoost -> a driver score in [0, 1]
  - runs SHAP -> the features pushing the score toward "driver"

The score is NOT calibrated to 0.5 (the model was trained with scale_pos_weight
on a ~118:1 imbalance), so we report it as a relative driver score plus reasons.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

MODEL_PATH = Path('saved_models/xgb_driver.json')
SPEC_PATH = Path('feature_spec.json')

# plain-language names for the SHAP reasons
PRETTY = {
    'Variant_Classification': 'mutation type',
    'PolyPhen_score': 'PolyPhen damage score',
    'SIFT_score': 'SIFT damage score',
    'substitution_type': 'DNA substitution',
    'has_domain': 'inside a protein domain',
    'IMPACT': 'Ensembl impact',
    'Consequence': 'consequence',
    'VAF': 'clonal fraction',
    'is_transition': 'transition/transversion',
    'indel_length': 'indel length',
    'variant_recurrence': 'times seen in tumors (recurrence)',
    'gene_mut_count': 'how mutated the gene is',
    'gene_truncating_frac': 'gene truncating fraction',
    'gene_hotspot_frac': 'gene hotspot concentration',
}


def load():
    """Load the model, SHAP explainer, and spec once (called at startup)."""
    spec = json.loads(SPEC_PATH.read_text())
    model = XGBClassifier(enable_categorical=True)
    model.load_model(MODEL_PATH)
    explainer = shap.TreeExplainer(model)
    return model, explainer, spec


def _row_to_frame(features, spec):
    """Build a 1-row DataFrame with the exact dtypes/categories training used."""
    data = {}
    for c in spec['cat_features']:
        val = features.get(c)
        # value not seen in training -> NaN (missing), same as training
        data[c] = pd.Categorical([val], categories=spec['cat_categories'][c])
    for c in spec['num_features']:
        val = features.get(c)
        data[c] = pd.array([np.nan if val is None else float(val)], dtype='float64')
    return pd.DataFrame(data)[spec['features']]


def predict(features, model, explainer, spec, top_n=3):
    """Return {score, reasons} for one annotated mutation."""
    df = _row_to_frame(features, spec)
    score = float(model.predict_proba(df)[0, 1])

    sv = np.asarray(explainer.shap_values(df))
    if sv.ndim == 3:          # some shap versions return (rows, features, classes)
        sv = sv[:, :, -1]
    contribs = sv[0]

    order = np.argsort(-contribs)[:top_n]
    reasons = []
    for i in order:
        if contribs[i] <= 0:
            continue
        feat = spec['features'][i]
        reasons.append({
            'feature': PRETTY.get(feat, feat),
            'value': features.get(feat),
            'push': round(float(contribs[i]), 3),
        })
    return {'score': score, 'reasons': reasons}


if __name__ == '__main__':
    if len(sys.argv) != 5:
        print('usage: python predict.py <chrom> <pos> <ref> <alt>')
        print('example: python predict.py 7 140753336 A T   (BRAF V600E)')
        sys.exit(1)

    import annotate

    model, explainer, spec = load()
    features = annotate.annotate(*sys.argv[1:5])
    gene, aa, ppos = features.get('_gene'), features.get('_amino_acids'), features.get('_protein_pos')

    result = predict(features, model, explainer, spec)
    print(f'\n{gene}  {aa} @ {ppos}')
    print(f'driver score: {result["score"]:.3f}   (higher = more driver-like)')
    print('top reasons pushing toward driver:')
    for r in result['reasons']:
        print(f'  {r["feature"]:24s} = {r["value"]}   (+{r["push"]})')
