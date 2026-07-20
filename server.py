"""FastAPI backend for the bespoke driver-classifier demo.

Serves our hand-built front-end (index.html) and one JSON endpoint, /predict,
that runs the existing pipeline: annotate (VEP + feature store) -> predict
(model + SHAP). The model is loaded once at startup and reused per request.

Run:  python server.py      then open http://127.0.0.1:8000
(needs: pip install fastapi uvicorn -- both usually already present with gradio)

Educational tool only -- NOT for clinical or diagnostic use.
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

import annotate
import predict

app = FastAPI(title='Cancer Driver Mutation Classifier')
MODEL, EXPLAINER, SPEC = predict.load()          # load the brain once
INDEX = Path(__file__).parent / 'index.html'


class Variant(BaseModel):
    chrom: str
    pos: str
    ref: str
    alt: str


@app.get('/', response_class=HTMLResponse)
def home():
    return INDEX.read_text(encoding='utf-8')


@app.post('/predict')
def do_predict(v: Variant):
    if not all([v.chrom.strip(), v.pos.strip(), v.ref.strip(), v.alt.strip()]):
        return JSONResponse({'error': 'Fill in all four fields.'}, status_code=400)
    try:
        pos = int(v.pos)
    except ValueError:
        return JSONResponse({'error': 'Position must be a number.'}, status_code=400)
    try:
        feats = annotate.annotate(v.chrom.strip(), pos, v.ref.strip(), v.alt.strip())
    except Exception as e:
        return JSONResponse(
            {'error': f'Could not annotate this variant ({type(e).__name__}). '
                      'VEP may be unreachable, or the coordinates may be invalid.'},
            status_code=502)

    r = predict.predict(feats, MODEL, EXPLAINER, SPEC)
    return {
        'gene': feats.get('_gene'),
        'aa': feats.get('_amino_acids'),
        'ppos': feats.get('_protein_pos'),
        'score': r['score'],
        'reasons': r['reasons'],
    }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
