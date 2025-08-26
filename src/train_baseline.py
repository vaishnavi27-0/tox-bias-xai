import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.multioutput import ClassifierChain
from joblib import dump

LABELS = ['toxic','severe_toxic','obscene','threat','insult','identity_hate']

def load_split(split):
    df = pd.read_csv(f"data/processed/{split}.csv")
    X = df['text'].astype(str)
    y = df[LABELS].values
    return X, y

def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    tfidf = TfidfVectorizer(max_features=100000, ngram_range=(1,2))
    Xtr = tfidf.fit_transform(X_train)
    Xv = tfidf.transform(X_val)

    # ClassifierChain often works nicely for multi-label dependencies
    base = LogisticRegression(max_iter=200, n_jobs=None, class_weight='balanced')
    clf = ClassifierChain(base)
    clf.fit(Xtr, y_train)

    y_pred = (clf.predict_proba(Xv) > 0.5).astype(int)
    print(classification_report(y_val, y_pred, target_names=LABELS, zero_division=0))

    Path("models").mkdir(exist_ok=True)
    dump(tfidf, "models/tfidf.joblib")
    dump(clf, "models/logreg_chain.joblib")

if __name__ == "__main__":
    main()
