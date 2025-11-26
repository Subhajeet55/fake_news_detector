# src/train.py
import argparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, roc_auc_score
import numpy as np
from src.preprocessing import load_and_prepare, train_test_split_df
from src.utils import save_pickle, save_metrics
import json

def train(data_dir="data", model_dir="models", max_features=5000):
    df = load_and_prepare(data_dir, use_title_only=True)
    X_train, X_test, y_train, y_test = train_test_split_df(df)

    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1,2))
    clf = LogisticRegression(max_iter=1000, solver="liblinear")

    pipeline = make_pipeline(vectorizer, clf)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline.named_steps['logisticregression'], "predict_proba") or True else None

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    metrics = {
        "accuracy": float(accuracy),
        "f1_score": float(f1),
    }

    # Save full pipeline (recommended) and also save vectorizer + model individually
    save_pickle(pipeline, f"{model_dir}/fake_news_pipeline.pkl")
    save_pickle(pipeline.named_steps['tfidfvectorizer'], f"{model_dir}/tfidf_vectorizer.pkl")
    save_pickle(pipeline.named_steps['logisticregression'], f"{model_dir}/fake_news_model.pkl")
    save_metrics(metrics, f"{model_dir}/metrics.json")

    print("Training complete.")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--model_dir", default="models")
    parser.add_argument("--max_features", type=int, default=5000)
    args = parser.parse_args()
    train(args.data_dir, args.model_dir, args.max_features)
