import streamlit as st
import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# ---------- Streamlit setup ----------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")
st.title("📰 Fake News Detector")

# ---------- NLTK setup ----------
nltk.download("stopwords", quiet=True)
ps = PorterStemmer()
STOP_WORDS = set(stopwords.words("english"))

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = re.sub("[^a-zA-Z]", " ", text)
    text = text.lower().split()
    text = [ps.stem(w) for w in text if w not in STOP_WORDS]
    return " ".join(text)

@st.cache_data(show_spinner=False)
def load_data(path: str = "train.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.fillna(" ")
    # Prefer using 'title' + 'text' if present; fallback to 'author' + 'title'
    if {"title", "text"}.issubset(df.columns):
        df["content"] = (df["title"].astype(str) + " " + df["text"].astype(str)).str.strip()
    else:
        # Fallback (less ideal)
        a = df["author"] if "author" in df.columns else ""
        t = df["title"] if "title" in df.columns else ""
        df["content"] = (a.astype(str) + " " + t.astype(str)).str.strip()
    return df

@st.cache_resource(show_spinner=True)
def train_model(df: pd.DataFrame):
    X = df["content"].values
    if "label" not in df.columns:
        raise ValueError("train.csv must contain a 'label' column with 0/1 labels.")
    y = df["label"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
        # stratify keeps class balance in train/test
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=preprocess_text,
            ngram_range=(1, 2),        # unigrams + bigrams
            min_df=3,                  # ignore ultra-rare noise
            max_df=0.95,               # ignore very common words
            sublinear_tf=True,         # log(1+tf)
            strip_accents="unicode"
        )),
        ("clf", LogisticRegression(
            class_weight="balanced",   # handle imbalance
            max_iter=5000,             # ensure convergence
            solver="liblinear",        # robust for sparse features
            random_state=42
        ))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    report = classification_report(y_test, y_pred, digits=3)
    return pipe, report, y_test, y_pred

# ---------- Load & Train ----------
try:
    df = load_data("train.csv")
    model, report, y_test, y_pred = train_model(df)
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

with st.expander("Model evaluation (on held-out test set)"):
    st.text(report)
    st.caption("Assumes labels: 0 = Real, 1 = Fake. Toggle below if your dataset is the opposite.")

# ---------- Inference UI ----------
invert_label_meaning = st.checkbox("My dataset uses 1 = Real and 0 = Fake (invert meanings)", value=False)
threshold = st.slider("Decision threshold for 'Fake' (probability of Fake ≥ threshold → Fake):",
                      min_value=0.10, max_value=0.90, value=0.50, step=0.05)

user_text = st.text_area("Paste a news title or article text", height=160, placeholder="Enter news here...")

def predict_label(text: str, invert: bool, thr: float):
    if not text.strip():
        return None

    # Get probabilities with the trained pipeline
    proba = model.predict_proba([text])[0]   # order corresponds to model.classes_
    classes = model.classes_.tolist()

    # Determine which index corresponds to FAKE under the chosen mapping
    # Default assumption: 1 = Fake, 0 = Real
    if not invert:
        if 1 not in classes:
            raise ValueError(f"Model classes are {classes}, expected a class '1'.")
        fake_idx = classes.index(1)
    else:
        # Inverted meaning: treat class 0 as "Fake"
        if 0 not in classes:
            raise ValueError(f"Model classes are {classes}, expected a class '0'.")
        fake_idx = classes.index(0)

    p_fake = float(proba[fake_idx])
    pred_fake = int(p_fake >= thr)

    # Map display to consistent words: "Fake" vs "Real"
    label_text = "Fake" if pred_fake == 1 else "Real"
    confidence = p_fake if pred_fake == 1 else (1.0 - p_fake)
    return label_text, p_fake, confidence

if st.button("Predict") or user_text.strip():
    result = predict_label(user_text, invert_label_meaning, threshold)
    if result is not None:
        label_text, p_fake, confidence = result
        if label_text == "Fake":
            st.error(f"🚨 Prediction: **Fake**  |  Confidence: {confidence*100:.2f}%  |  P(Fake)={p_fake:.3f}")
        else:
            st.success(f"✅ Prediction: **Real**  |  Confidence: {confidence*100:.2f}%  |  P(Fake)={p_fake:.3f}")
        st.caption("Tip: If results look biased, try adjusting the threshold or toggling the label meaning above.")
