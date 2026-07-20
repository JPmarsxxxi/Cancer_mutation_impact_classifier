"""Feature store: the offline-computed 'behavior' features, served by lookup.

Some features (recurrence, gene statistics) can't be computed from a single input
variant -- they need the whole cohort. So we compute them ONCE offline and save two
small tables. Training joins them onto its rows; serving looks them up per request.
Same tables in both worlds => no train/serve skew.

Recurrence is keyed by PROTEIN change (gene:position:alt_aa), not genomic coordinates,
because genomic coords are genome-build specific (MAF is GRCh37, VEP serving is GRCh38 --
the same mutation has different coords, so a genomic key would silently miss at serving).
A protein change like V600E is build-independent and is the true unit of a hotspot.

Tables (written to data/):
  variant_recurrence.parquet : key 'gene:pos:alt_aa' -> recurrence  (only >= 2;
                               singletons default to 1, so shipping them is wasteful)
  gene_stats.parquet         : Hugo_Symbol -> gene_mut_count,
                               gene_truncating_frac, gene_hotspot_frac

usage: python features_store.py   # (re)build the tables from data/mutations.parquet
"""

from pathlib import Path

import pandas as pd

DATA = Path('data')
VAR_PATH = DATA / 'variant_recurrence.parquet'
GENE_PATH = DATA / 'gene_stats.parquet'

BEHAVIOR_FEATURES = ['variant_recurrence', 'gene_mut_count',
                     'gene_truncating_frac', 'gene_hotspot_frac']
# tried recurrence_rel (variant_recurrence / gene_max_recurrence) to fix the
# passenger-in-cancer-gene false positives -- it OVERFIT (best_iteration crashed
# 81->6, PR-AUC 0.61->0.54) because the ratio is gene-specific and doesn't transfer
# across held-out genes. Rejected. See LEARNINGS #16.

# truncating consequences = the tumor-suppressor signature
TRUNCATING = {
    'Nonsense_Mutation', 'Frame_Shift_Del', 'Frame_Shift_Ins',
    'Splice_Site', 'Nonstop_Mutation', 'Translation_Start_Site',
}

# a variant nobody has seen before: not a known hotspot. Training singletons are 1,
# so serving must default to 1 too -- identical cold-start in both worlds.
RECURRENCE_DEFAULT = 1

_cache = None


def _keys(df):
    """Genomic key 'chrom:pos:ref:alt' -- used only to dedupe variants in training."""
    return (df['Chromosome'].astype(str) + ':' + df['Start_Position'].astype(str)
            + ':' + df['Reference_Allele'].astype(str) + ':'
            + df['Tumor_Seq_Allele2'].astype(str))


def _protein_keys(df):
    """Build-independent recurrence key 'gene:pos:alt_aa' from Hugo_Symbol + HGVSp_Short.

    'p.V600E' -> gene:600:E ; 'p.R213*' -> gene:213:* . Rows with no protein position
    (non-coding, synonymous '=', missing) become NaN and will default to recurrence 1.
    Serving builds the same key from VEP's protein_start + amino_acids ('V/E' -> 'E').
    """
    gene = df['Hugo_Symbol'].astype(str)
    ext = df['HGVSp_Short'].astype(str).str.extract(r'^p?\.?([A-Za-z*])(\d+)([A-Za-z*]?)')
    pos, alt = ext[1], ext[2]
    key = gene + ':' + pos + ':' + alt.fillna('')
    return key.where(pos.notna())


def build_lookups():
    """Compute the two tables from the full cohort MAF and save them."""
    m = pd.read_parquet(
        DATA / 'mutations.parquet',
        columns=['Hugo_Symbol', 'HGVSp_Short', 'Variant_Classification'],
    )
    pkey = _protein_keys(m)
    prec = pkey.map(pkey.value_counts()).astype('float32')   # per-row protein recurrence

    # variant table: only informative (recurrence >= 2); the rest default to 1
    var = (pd.DataFrame({'key': pkey, 'recurrence': prec})
           .dropna(subset=['key']).drop_duplicates('key'))
    var = var[var['recurrence'] >= 2].copy()
    var['recurrence'] = var['recurrence'].astype('int32')
    var.to_parquet(VAR_PATH, index=False)

    # gene table: size, truncating fraction, hotspot concentration
    tmp = pd.DataFrame({
        'gene': m['Hugo_Symbol'].astype(str),
        'rec': prec,
        'trunc': m['Variant_Classification'].isin(TRUNCATING).astype('float32'),
    })
    g = tmp.groupby('gene')
    gene = pd.DataFrame({
        'gene_mut_count': g.size().astype('int32'),
        'gene_truncating_frac': g['trunc'].mean().astype('float32'),
        'gene_hotspot_frac': (g['rec'].max() / g.size()).astype('float32'),
    }).reset_index().rename(columns={'gene': 'Hugo_Symbol'})
    gene.to_parquet(GENE_PATH, index=False)

    print(f'variant_recurrence.parquet : {len(var):,} protein changes with recurrence >= 2')
    print(f'gene_stats.parquet         : {len(gene):,} genes')
    print(f'  recurrence range: {int(var["recurrence"].min())}..{int(var["recurrence"].max())}')


def load_lookups():
    """Load both tables once: (var_dict key->recurrence, gene_stats DataFrame)."""
    global _cache
    if _cache is None:
        var = pd.read_parquet(VAR_PATH)
        var_dict = dict(zip(var['key'], var['recurrence']))
        gene = pd.read_parquet(GENE_PATH).set_index('Hugo_Symbol')
        _cache = (var_dict, gene)
    return _cache


def add_behavior_columns(df):
    """Training path: join the behavior features onto a DataFrame (vectorized)."""
    var_dict, gene = load_lookups()
    pkey = _protein_keys(df)
    df['variant_recurrence'] = pkey.map(var_dict).fillna(RECURRENCE_DEFAULT).astype('int32')
    stats = gene.reindex(df['Hugo_Symbol'].astype(str).values).reset_index(drop=True)
    for c in ['gene_mut_count', 'gene_truncating_frac', 'gene_hotspot_frac']:
        df[c] = stats[c].values
    return df


def behavior_for(gene_symbol, protein_pos, amino_acids):
    """Serving path: look up behavior features from gene + protein change.

    amino_acids is VEP's 'ref/alt' (e.g. 'V/E'); we key on gene:pos:alt_aa to match
    training. gene stats are keyed by gene symbol (already build-independent).
    """
    var_dict, gene = load_lookups()
    rec = RECURRENCE_DEFAULT
    if gene_symbol and protein_pos and amino_acids and '/' in str(amino_acids):
        alt_aa = str(amino_acids).split('/')[1]
        key = f'{gene_symbol}:{int(protein_pos)}:{alt_aa}'
        rec = var_dict.get(key, RECURRENCE_DEFAULT)
    out = {'variant_recurrence': rec}
    if gene_symbol in gene.index:
        row = gene.loc[gene_symbol]
        out['gene_mut_count'] = float(row['gene_mut_count'])
        out['gene_truncating_frac'] = float(row['gene_truncating_frac'])
        out['gene_hotspot_frac'] = float(row['gene_hotspot_frac'])
    else:
        out['gene_mut_count'] = None       # novel gene: unknown, XGBoost handles missing
        out['gene_truncating_frac'] = None
        out['gene_hotspot_frac'] = None
    return out


if __name__ == '__main__':
    build_lookups()
