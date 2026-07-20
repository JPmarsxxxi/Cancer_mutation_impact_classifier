"""Offline discrimination check: do known drivers outscore known passengers?

Pulls features straight from the cached training MAF (no VEP), so it tests the
brain + SHAP path on named, interpretable examples. The hard question this answers:
does the model separate drivers from passengers -- especially passengers that sit
INSIDE cancer genes (the case where a naive 'gene = driver' model false-positives)?

Refreshed for the 16-feature model: build_features() gives the 12 annotation
features, then features_store.add_behavior_columns() adds the 4 behavior features
(recurrence + gene stats) via the protein key -- exactly as training/serving do.
"""

import statistics as st

import pandas as pd

import predict
import train
import features_store

FAMOUS_DRIVERS = [
    ('KRAS', 'p.G12D'), ('KRAS', 'p.G12V'), ('KRAS', 'p.G12C'),
    ('BRAF', 'p.V600E'), ('EGFR', 'p.L858R'), ('NRAS', 'p.Q61R'),
    ('PIK3CA', 'p.E545K'), ('PIK3CA', 'p.H1047R'), ('IDH1', 'p.R132H'),
    ('TP53', 'p.R175H'), ('TP53', 'p.R248Q'), ('TP53', 'p.R273H'),
]
FAMOUS_BENIGN = [('TP53', 'p.P72R')]   # common polymorphism in a top cancer gene


def build(sub):
    """12 annotation features + 4 behavior features, from the MAF (offline)."""
    b = train.build_features(sub.copy())
    return features_store.add_behavior_columns(b)


def feats(row):
    return {f: (None if pd.isna(row[f]) else row[f]) for f in train.FEATURES}


def score_named(pairs, mut, m, e, s, reasons=False):
    out = []
    for g, h in pairs:
        sub = mut[(mut['Hugo_Symbol'] == g) & (mut['HGVSp_Short'] == h)]
        if sub.empty:
            print(f'  {g:7s} {h:10s} not in MAF')
            continue
        r = predict.predict(feats(build(sub).iloc[0]), m, e, s)
        out.append(r['score'])
        line = f'  {g:7s} {h:10s} score {r["score"]:.3f}'
        if reasons:
            line += '   ' + ', '.join(f'{x["feature"]}(+{x["push"]})' for x in r['reasons'])
        print(line)
    return out


def score_rows(df, m, e, s, label):
    b = build(df)
    out = []
    for i in range(len(b)):
        row = b.iloc[i]
        sc = predict.predict(feats(row), m, e, s)['score']
        out.append(sc)
        print(f'  {row["Hugo_Symbol"]:7s} {label:10s} score {sc:.3f}')
    return out


def main():
    mut = pd.read_parquet('data/mutations.parquet')
    m, e, s = predict.load()

    print('=== famous DRIVERS (expect HIGH) ===')
    drivers = score_named(FAMOUS_DRIVERS, mut, m, e, s)

    print('\n=== famous BENIGN inside a cancer gene (expect LOW) ===')
    benign = score_named(FAMOUS_BENIGN, mut, m, e, s, reasons=True)

    # systematic hard passengers: real non-driver mutations INSIDE cancer genes
    dg = train.load_driver_genes()
    lab = train.label_mutations(mut, dg)
    hard = lab[(lab['Hugo_Symbol'].isin(dg)) & (lab['driver'] == 0)
               & (~lab['IMPACT'].isin(['LOW', 'MODIFIER']))]
    print('\n=== random HARD passengers: non-driver mutations inside cancer genes (expect LOW) ===')
    hard_scores = score_rows(hard.sample(12, random_state=0), m, e, s, 'passenger')

    print('\n=== random SILENT mutations (easy passengers, expect LOW) ===')
    silent = mut[mut['Variant_Classification'] == 'Silent'].sample(8, random_state=0)
    silent_scores = score_rows(silent, m, e, s, 'silent')

    print('\n=== summary (median score, and how many false-positive above 0.5) ===')

    def rep(name, xs):
        if xs:
            print(f'  {name:24s} median {st.median(xs):.3f}   n={len(xs)}   '
                  f'>0.5: {sum(x > 0.5 for x in xs)}/{len(xs)}')

    rep('famous drivers', drivers)
    rep('benign-in-cancer-gene', benign)
    rep('hard passengers', hard_scores)
    rep('silent passengers', silent_scores)


if __name__ == '__main__':
    main()
