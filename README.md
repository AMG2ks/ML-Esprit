# Human vs AI Text Detection — Technical Guide

End-to-end pipeline to train, calibrate, and serve a TF‑IDF + classifier for detecting AI-generated text. Components:
- `eda.ipynb` — full training workflow.
- `detect_ai.py` — CLI inference tool.
- `artifacts/` — saved vectorizer/model/meta produced by the notebook.
- `human vs ai text/` — dataset folder (parquet/csv), git-ignored.

## Environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # ensure versions match the notebook kernel
```

## Data layout
Place files under `human vs ai text/`:
- `data.parquet` (preferred; columns: text, source, prompt_id, text_length, word_count)
- `prompts.parquet` (for prompt join/readability)
CSV fallback is allowed but capped to 200k rows to avoid OOM. Adjust in the notebook if you need more.

## Training pipeline (eda.ipynb)
1) Load data: prefers parquet; falls back to limited CSV if parquet missing/fails. Basic column subset.
2) Sampling: optional downsample via `SAMPLE_SIZE`; applied after load (adjust if memory bound).
3) Cleaning/labels:
   - Strip text, drop missing, remove ultra-short (`MIN_CHARS`).
   - Binary label: 0 = Human, 1 = AI (any non-Human source).
4) Split: stratified train/val/test with `RANDOM_STATE`.
5) Features: TF‑IDF word + bigram, `max_features=200_000`, `min_df=5`, Unicode strip.
6) Models trained/evaluated on val:
   - Logistic Regression (balanced)
   - Linear SVM
   - Multinomial NB
   - XGBoost (hist, 300 trees, depth 6, subsample/colsample 0.8)
7) Selection: best by F1 on val.
8) Calibration: Platt scaling (`CalibratedClassifierCV`) on best model, then threshold tuned for max F1 on val.
9) Metrics: val/test metrics reported (calibrated if available).
10) Artifacts saved to `artifacts/`:
    - `tfidf_vectorizer.joblib`
    - `best_model.joblib` (calibrated model if present)
    - `meta.json` (model name, metrics, calibrated flag, tuned threshold, vectorizer config)

Re-run the notebook after code/data changes to refresh artifacts.

## Inference (detect_ai.py)
Requires artifacts in `artifacts/`. Examples:
```bash
python detect_ai.py --text "This is a quick test."
python detect_ai.py --path /path/to/file.txt
python detect_ai.py --path /path/to/file.txt --json   # JSON output
```
Behavior:
- Loads vectorizer/model/meta; applies saved threshold if present, otherwise uses model predictions.
- Accepts raw text or file input; UTF-8 read with replacement on decode errors.
- You can override artifact directory with `--artifacts /custom/dir`.

Expected JSON fields (when `--json`):
```json
{
  "source": "...",          // input source
  "pred_name": "AI|Human",
  "pred_label": 1,          // 1=AI, 0=Human
  "score_ai": 0.85,         // continuous score
  "threshold_used": 0.48,   // if available in meta
  "model": "XGBoost",       // from meta
  "calibrated": true        // from meta
}
```

## Operational notes
- Portability: swap `DATA_DIR` to an env/config path; current notebook uses an absolute path.
- Memory: bigram TF‑IDF with 200k features can be heavy; monitor RAM and reduce `max_features`/increase `min_df` if needed.
- Class imbalance: Logistic Regression uses `class_weight="balanced"`; other models do not. Adjust if imbalance shifts.
- Reproducibility: `RANDOM_STATE=42` set; consider pinning `scikit-learn`/`xgboost` versions in `requirements.txt` for consistent results.
- Leakage: Only `text` is featurized; prompts joined for readability only.
- CSV fallback: defaults to 200k rows; raise carefully if you have sufficient memory.

## Quick checklist to update the model
1) Activate env, ensure data present.
2) Run `eda.ipynb` top-to-bottom (refreshes artifacts and meta).
3) Verify `artifacts/` contains updated `tfidf_vectorizer.joblib`, `best_model.joblib`, `meta.json`.
4) Score with `detect_ai.py` as above (optionally `--json` for structured output).


