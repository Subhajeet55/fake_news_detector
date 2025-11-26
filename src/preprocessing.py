# src/preprocessing.py
import re
import string
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple
import nltk

# ensure nltk resources
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def clean_text(text: str) -> str:
    """Lowercase, remove urls, punctuation, numbers, stopwords, and lemmatize."""
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)

def load_and_prepare(data_dir: str = "data", use_title_only: bool = True) -> pd.DataFrame:
    """Load Fake.csv and True.csv from data_dir and return cleaned DataFrame."""
    fake_path = f"{data_dir}/Fake.csv"
    true_path = f"{data_dir}/True.csv"

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df = fake_df.copy()
    true_df = true_df.copy()

    fake_df["label"] = 0
    true_df["label"] = 1

    # Use title if available, else fallback to text
    if use_title_only:
        fake_df = fake_df[["title", "label"]].rename(columns={"title": "text"})
        true_df = true_df[["title", "label"]].rename(columns={"title": "text"})
    else:
        fake_df = fake_df[["text", "label"]]
        true_df = true_df[["text", "label"]]

    df = pd.concat([fake_df, true_df], axis=0).reset_index(drop=True)
    df["text"] = df["text"].fillna("").astype(str)
    df["clean_text"] = df["text"].apply(clean_text)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

def train_test_split_df(df, test_size=0.25, random_state=42) -> Tuple:
    X = df["clean_text"]
    y = df["label"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
