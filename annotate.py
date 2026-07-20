"""Box 2: turn a user's mutation into the 16 features the model expects.

Input: genomic variant as chrom, pos, ref, alt (e.g. 12 25245350 C T -> KRAS G12D).
Output: a dict of the 16 features, in the same vocabulary training used.

Feature sources:
  local  -- computed from ref/alt: Variant_Type, substitution_type, indel_length, is_transition
  VEP    -- fetched live: Consequence, IMPACT, SIFT, PolyPhen, has_domain, Variant_Classification
  missing -- sequencing-only facts a user cannot supply: VAF, t_depth, NCALLERS, GMAF_num
            (these become None; XGBoost handles missing natively, and SHAP showed the
             model already ignores them)

MVP handles SNVs. Indels need different VEP coordinates -- see TODO in _query_vep.
"""

import json
import sys
import time
from pathlib import Path

import requests

import features_store

VEP_URL = 'https://rest.ensembl.org/vep/human/region'

# Genomic variants are immutable, so VEP responses are safe to cache forever
# (for a fixed VEP version). A hit means no network call -- the tool keeps
# working for known mutations even when Ensembl is down. Delete the file to
# re-fetch (e.g. after a VEP version change).
CACHE_PATH = Path('data/vep_cache.json')
_cache = None


def _get_cache():
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    return _cache


def _save_cache():
    CACHE_PATH.parent.mkdir(exist_ok=True)
    CACHE_PATH.write_text(json.dumps(_cache, indent=1))

# Ensembl's public server hiccups under load (500/503) and rate-limits (429).
# A serving tool must expect that and retry rather than crash on the first blip.
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 4

# VEP speaks SO terms; the model learned on the MAF's Variant_Classification names.
# This table translates VEP's vocabulary into the model's. (the anti-skew step)
SO_TO_VC = {
    'stop_gained': 'Nonsense_Mutation',
    'frameshift_variant': None,  # decided by indel sign below
    'splice_acceptor_variant': 'Splice_Site',
    'splice_donor_variant': 'Splice_Site',
    'start_lost': 'Translation_Start_Site',
    'stop_lost': 'Nonstop_Mutation',
    'missense_variant': 'Missense_Mutation',
    'inframe_insertion': 'In_Frame_Ins',
    'inframe_deletion': 'In_Frame_Del',
    'protein_altering_variant': 'Missense_Mutation',
    'splice_region_variant': 'Splice_Region',
    'synonymous_variant': 'Silent',
    'stop_retained_variant': 'Silent',
    '5_prime_UTR_variant': "5'UTR",
    '3_prime_UTR_variant': "3'UTR",
    'intron_variant': 'Intron',
    'upstream_gene_variant': "5'Flank",
    'downstream_gene_variant': "3'Flank",
    'non_coding_transcript_exon_variant': 'RNA',
}
# severity order: pick the most severe consequence a transcript reports
SO_PRIORITY = list(SO_TO_VC.keys())


def vep_get(url):
    """GET a VEP url with retries on transient failures. Returns top result dict or {}.

    Shared by the serving path (_query_vep) and the audit (which hits a different
    assembly endpoint), so the retry behaviour is identical everywhere.
    """
    last = MAX_RETRIES - 1
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(
                url,
                headers={'Content-Type': 'application/json'},
                params={'canonical': 1, 'domains': 1},
                timeout=60,
            )
        except requests.exceptions.RequestException as e:
            # couldn't finish the call (timeout, dropped connection) -> retry
            if attempt < MAX_RETRIES:
                wait = 2 ** attempt
                print(f'  VEP {type(e).__name__}, retry {attempt}/{last} in {wait}s...')
                time.sleep(wait)
                continue
            raise RuntimeError(f'VEP unreachable after {MAX_RETRIES} attempts: {e}')

        # server answered with a transient error code -> retry
        if r.status_code in RETRY_STATUS and attempt < MAX_RETRIES:
            wait = float(r.headers.get('Retry-After', 2 ** attempt))
            print(f'  VEP {r.status_code}, retry {attempt}/{last} in {wait:.0f}s...')
            time.sleep(wait)
            continue
        r.raise_for_status()
        data = r.json()
        return data[0] if data else {}
    raise RuntimeError(f'VEP unavailable after {MAX_RETRIES} attempts')


def _query_vep(chrom, pos, ref, alt):
    """Serving fetch (GRCh38): cache first, then live."""
    cache = _get_cache()
    key = f'{chrom}:{pos}:{ref}:{alt}'
    if key in cache:
        return cache[key]
    # TODO indels: VEP region coordinates differ for insertions/deletions.
    result = vep_get(f'{VEP_URL}/{chrom}:{pos}-{pos}/{alt}')
    cache[key] = result
    _save_cache()
    return result


def _pick_transcript(vep):
    """Training used the canonical transcript; pick it, else the first.

    Known limitation (annotation version drift): today's Ensembl canonical
    transcript can differ from the one the frozen MAF used, and occasionally
    lacks a PolyPhen score (e.g. KRAS G12D). We leave PolyPhen missing in that
    case rather than borrow a possibly-wrong value from another isoform;
    XGBoost handles the missing feature natively.
    """
    tcs = vep.get('transcript_consequences', [])
    for t in tcs:
        if t.get('canonical') == 1:
            return t
    return tcs[0] if tcs else {}


def _classify(terms, indel_length):
    """Most severe SO term -> (Variant_Classification, Consequence SO term)."""
    for so in SO_PRIORITY:
        if so in terms:
            if so == 'frameshift_variant':
                vc = 'Frame_Shift_Ins' if indel_length > 0 else 'Frame_Shift_Del'
            else:
                vc = SO_TO_VC[so]
            return vc, so
    return None, (terms[0] if terms else None)


def annotate(chrom, pos, ref, alt):
    """Serving path: fetch VEP (GRCh38, cached) then build the full feature row."""
    chrom, pos, ref, alt = str(chrom), int(pos), ref.upper(), alt.upper()
    vep = _query_vep(chrom, pos, ref, alt)
    feats = features_from_vep(vep, ref, alt)
    # behavior features from the feature store, keyed by protein change (build-independent).
    # same tables training used => a known hotspot gets the same recurrence in both worlds.
    feats.update(features_store.behavior_for(
        feats['_gene'], feats['_protein_pos'], feats['_amino_acids']))
    return feats


def features_from_vep(vep, ref, alt):
    """Turn a VEP response + ref/alt into the 16 features.

    The single feature-builder shared by serving and the skew audit, so both
    worlds compute features with identical code (the anti-skew principle).
    """
    ref, alt = ref.upper(), alt.upper()

    # --- local features (from ref/alt only) ---
    ref_len = 0 if ref == '-' else len(ref)
    alt_len = 0 if alt == '-' else len(alt)
    indel_length = alt_len - ref_len
    is_snp = ref_len == 1 and alt_len == 1 and ref in 'ACGT' and alt in 'ACGT' and ref != alt

    if is_snp:
        variant_type = 'SNP'
    elif alt_len > ref_len:
        variant_type = 'INS'
    else:
        variant_type = 'DEL'

    comp = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
    if is_snp:
        r_, a_ = (comp[ref], comp[alt]) if ref in 'AG' else (ref, alt)
        substitution_type = f'{r_}>{a_}'
    else:
        substitution_type = None
    is_transition = 1 if (ref + alt) in ('AG', 'GA', 'CT', 'TC') else 0

    # --- VEP features ---
    t = _pick_transcript(vep)
    terms = t.get('consequence_terms', [])
    variant_classification, consequence = _classify(terms, indel_length)

    # match training: collapse SIFT's drifting confidence suffix
    sift_label = t.get('sift_prediction')
    if sift_label:
        sift_label = sift_label.replace('_low_confidence', '')

    return {
        # categorical
        'Variant_Classification': variant_classification,
        'Variant_Type': variant_type,
        'IMPACT': t.get('impact'),
        'Consequence': consequence,
        'SIFT_label': sift_label,
        'PolyPhen_label': t.get('polyphen_prediction'),
        'substitution_type': substitution_type,
        # numeric
        'SIFT_score': t.get('sift_score'),
        'PolyPhen_score': t.get('polyphen_score'),
        'VAF': None,        # sequencing-only, unavailable at serving
        'GMAF_num': None,   # not requested from VEP (model ignores it)
        'NCALLERS': None,   # TCGA pipeline artifact, unavailable
        't_depth': None,    # sequencing-only, unavailable
        'indel_length': indel_length,
        'has_domain': 1 if t.get('domains') else 0,
        'is_transition': is_transition,
        # context (not a feature, handy for display)
        '_gene': t.get('gene_symbol'),
        '_amino_acids': t.get('amino_acids'),
        '_protein_pos': t.get('protein_start'),
    }


if __name__ == '__main__':
    if len(sys.argv) != 5:
        print('usage: python annotate.py <chrom> <pos> <ref> <alt>')
        print('example: python annotate.py 12 25245350 C T   (KRAS G12D)')
        sys.exit(1)

    row = annotate(*sys.argv[1:5])
    gene = row.pop('_gene')
    aa = row.pop('_amino_acids')
    ppos = row.pop('_protein_pos')
    print(f'gene: {gene}   change: {aa} @ {ppos}\n')
    for k, v in row.items():
        print(f'  {k:24s} {v}')
