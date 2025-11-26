# src/utils.py
import json
from pathlib import Path
import joblib
from sklearn.base import BaseEstimator

def save_pickle(obj, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)

def load_pickle(path: str):
    return joblib.load(path)

def save_metrics(metrics: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
