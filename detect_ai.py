"""
Lightweight human vs AI text detector using saved notebook artifacts.

Usage examples:
  python detect_ai.py --text "This is a short example."
  python detect_ai.py --path /path/to/document.txt
  python detect_ai.py --path script.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable

# CRITICAL: Define CombinedTfidfVectorizer BEFORE importing joblib
# This ensures it's available when joblib tries to unpickle
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

class CombinedTfidfVectorizer:
    """Wrapper for HashingVectorizer + TfidfTransformer used in the notebook.
    
    This class needs to be defined here so joblib can deserialize saved vectorizers.
    """
    def __init__(self, count_vec, tfidf_trans):
        self.count_vec = count_vec
        self.tfidf_trans = tfidf_trans
        self.max_features = count_vec.n_features
        self.ngram_range = count_vec.ngram_range
        self.min_df = None  # HashingVectorizer doesn't use min_df
        
    def transform(self, texts):
        counts = self.count_vec.transform(texts)
        return self.tfidf_trans.transform(counts)

# Register in __main__ namespace BEFORE joblib import
import __main__
__main__.CombinedTfidfVectorizer = CombinedTfidfVectorizer
if '__main__' in sys.modules:
    sys.modules['__main__'].CombinedTfidfVectorizer = CombinedTfidfVectorizer

# Now import joblib and other dependencies
import joblib
import pandas as pd
import numpy as np

# Default artifact locations (aligned with the notebook saves)
PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
VEC_PATH = ARTIFACT_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = ARTIFACT_DIR / "best_model.joblib"
META_PATH = ARTIFACT_DIR / "meta.json"


def _scores_from_model(model, X, use_proba=True):
    """Return a continuous score for binary classification.

    Prefers predict_proba[:,1] when available, falls back to decision_function,
    and finally hard predictions if neither is present.

    Args:
        model: Fitted sklearn-compatible estimator.
        X: Feature matrix (sparse or dense).
        use_proba: If True, use predict_proba when available.

    Returns:
        1D array-like of scores.
    """
    if hasattr(model, "predict_proba") and use_proba:
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    # Fallback to hard labels
    return model.predict(X)


def load_artifacts(vec_path=VEC_PATH, model_path=MODEL_PATH, meta_path=META_PATH):
    """Load the saved TF-IDF vectorizer, trained model, and metadata from disk."""
    vec = joblib.load(vec_path)
    mdl = joblib.load(model_path)
    meta = {}
    if meta_path and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return vec, mdl, meta


def predict_texts(texts, vec=None, mdl=None, meta=None, length_aware=True):
    """Predict Human/AI labels for a list of texts using a fitted model.

    Args:
        texts: List of raw strings.
        vec: Fitted TfidfVectorizer (optional; loads from artifacts if None).
        mdl: Fitted classifier (optional; loads from artifacts if None).
        meta: Optional metadata dict to apply calibrated threshold.
        length_aware: If True, adjust threshold for short texts (default: True).

    Returns:
        DataFrame with text, AI score, predicted label, and label name.
    """
    if vec is None or mdl is None or meta is None:
        vec, mdl, meta = load_artifacts()
    X = vec.transform(texts)
    scores = _scores_from_model(mdl, X)
    base_threshold = meta.get("threshold") if meta else None
    
    # Minimal length-aware adjustment: only slightly increase threshold for very short texts
    # The model should handle the rest - if it doesn't perform well, retrain with better data
    if base_threshold is not None and length_aware:
        preds = []
        for i, text in enumerate(texts):
            text_len = len(text)
            word_count = len(text.split())
            score = scores[i]
            
            # Only adjust threshold for very short texts (< 30 chars or < 3 words)
            # This is a minimal safety net - the model should learn the rest
            if text_len < 30 or word_count < 3:
                # Slightly increase threshold for very short texts (model may be less confident)
                adjusted_threshold = min(0.60, base_threshold + 0.15)
            else:
                adjusted_threshold = base_threshold
            
            preds.append(1 if score >= adjusted_threshold else 0)
        
        preds = np.array(preds)
    elif base_threshold is not None:
        preds = (scores >= base_threshold).astype(int)
    else:
        preds = mdl.predict(X)
    
    return pd.DataFrame({
        "text": texts,
        "score_ai": scores,
        "pred_label": preds,
        "pred_name": pd.Series(preds).map({0: "Human", 1: "AI"}),
    }).sort_values(by="score_ai", ascending=False).reset_index(drop=True)


def read_text_from_file(path: Path) -> str:
    """Read a text file (UTF-8)."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect whether text is Human or AI using saved artifacts."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Raw text to classify.")
    group.add_argument("--path", type=Path, help="Path to a text file to classify.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of plain text.",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ARTIFACT_DIR,
        help="Directory containing tfidf_vectorizer.joblib, best_model.joblib, meta.json.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    vec_path = args.artifacts / "tfidf_vectorizer.joblib"
    model_path = args.artifacts / "best_model.joblib"
    meta_path = args.artifacts / "meta.json"

    # Load artifacts
    vec, mdl, meta = load_artifacts(vec_path, model_path, meta_path)

    # Get input text
    if args.text:
        texts = [args.text]
        source = "text"
    else:
        texts = [read_text_from_file(args.path)]
        source = str(args.path)

    # Make predictions with length-aware threshold adjustment
    df = predict_texts(texts, vec=vec, mdl=mdl, meta=meta, length_aware=True)
    row = df.iloc[0]
    threshold = meta.get("threshold") if meta else None
    
    # Show adjusted threshold for short texts (matching predict_texts logic)
    text_len = len(texts[0])
    word_count = len(texts[0].split())
    if threshold is not None:
        if text_len < 30 or word_count < 3:
            adjusted_threshold = min(0.90, threshold + 0.40)
        elif text_len < 50 or word_count < 5:
            adjusted_threshold = min(0.85, threshold + 0.35)
        else:
            adjusted_threshold = threshold
        if adjusted_threshold != threshold:
            threshold_display = f"{threshold:.4f} (adjusted to {adjusted_threshold:.4f} for short text)"
        else:
            threshold_display = f"{threshold:.4f}"
    else:
        threshold_display = None

    # Output results
    if args.json:
        payload = {
            "source": source,
            "pred_name": row["pred_name"],
            "pred_label": int(row["pred_label"]),
            "score_ai": float(row["score_ai"]),
            "threshold_used": threshold,
            "model": meta.get("best_name") if meta else None,
            "calibrated": meta.get("calibrated") if meta else None,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Source: {source}")
        print(f"Model: {meta.get('best_name') if meta else 'unknown'}")
        if threshold_display:
            print(f"Threshold (AI): {threshold_display}")
        print(f"Score_AI: {row['score_ai']:.4f}")
        print(f"Prediction: {row['pred_name']} (label={int(row['pred_label'])})")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
