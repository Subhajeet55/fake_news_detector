# app/predict.py
from pathlib import Path
import joblib
import numpy as np

MODEL_PIPELINE_PATH = Path("models/fake_news_pipeline.pkl")
VECTORIZER_PATH = Path("models/tfidf_vectorizer.pkl")
MODEL_PATH = Path("models/fake_news_model.pkl")

def load_pipeline():
    if MODEL_PIPELINE_PATH.exists():
        return joblib.load(MODEL_PIPELINE_PATH)
    # fallback: load vectorizer & model separately
    if VECTORIZER_PATH.exists() and MODEL_PATH.exists():
        vec = joblib.load(VECTORIZER_PATH)
        model = joblib.load(MODEL_PATH)
        # create a small wrapper-like pipeline
        class SimplePipeline:
            def __init__(self, vec, model):
                self.vec = vec
                self.model = model
            def predict(self, X):
                Xv = self.vec.transform(X)
                return self.model.predict(Xv)
            def predict_proba(self, X):
                Xv = self.vec.transform(X)
                if hasattr(self.model, "predict_proba"):
                    return self.model.predict_proba(Xv)
                # approximate from decision function if not present
                if hasattr(self.model, "decision_function"):
                    df = self.model.decision_function(Xv)
                    # sigmoid
                    probs = 1 / (1 + np.exp(-df))
                    return np.vstack([1-probs, probs]).T
                # fallback
                return np.vstack([np.zeros(len(Xv)), np.ones(len(Xv))]).T
        return SimplePipeline(vec, model)
    raise FileNotFoundError("Model not found. Please run src.train to produce models/")

def predict_text_list(pipeline, texts):
    """Return list of dicts: {'text':..., 'label':0/1, 'prob':float}"""
    preds = pipeline.predict(texts)
    probs = None
    try:
        probs = pipeline.predict_proba(texts)[:, 1]
    except Exception:
        probs = [None] * len(texts)
    results = []
    for t, p, pr in zip(texts, preds, probs):
        results.append({
            "text": t,
            "label": int(p),
            "prob": float(pr) if pr is not None else None
        })
    return results
