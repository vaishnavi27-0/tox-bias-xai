import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

LABELS = ['toxic','severe_toxic','obscene','threat','insult','identity_hate']

def load_jigsaw(path="data/raw/train.csv"):
    df = pd.read_csv(path)
    # Ensure missing text handled
    df['comment_text'] = df['comment_text'].astype(str).fillna("")
    # Targets to float32 for BCEWithLogits later
    y = df[LABELS].astype('float32')
    X = df['comment_text']
    return X, y, df

def split_and_save():
    X, y, df = load_jigsaw()
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y['toxic']>0.5)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp['toxic']>0.5)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'text': X_train}).join(y_train).to_csv("data/processed/train.csv", index=False)
    pd.DataFrame({'text': X_val}).join(y_val).to_csv("data/processed/val.csv", index=False)
    pd.DataFrame({'text': X_test}).join(y_test).to_csv("data/processed/test.csv", index=False)

if __name__ == "__main__":
    split_and_save()
