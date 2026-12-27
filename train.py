"""Arabic sentiment analysis on hotel reviews (HARD dataset)."""
import io
import re
import urllib.request
import zipfile
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

URL = ("https://raw.githubusercontent.com/elnagara/HARD-Arabic-Dataset/"
       "master/data/balanced-reviews.zip")

'''def load_data():
    with zipfile.ZipFile("balanced-reviews.zip") as z:
        with z.open("balanced-reviews.txt") as f:
            df = pd.read_csv(f, sep="\t", encoding="utf-16")
    return df[["review", "rating"]].dropna()'''

def load_data():
    if not os.path.exists("balanced-reviews.zip"):
        urllib.request.urlretrieve(URL, "balanced-reviews.zip")
    with zipfile.ZipFile("balanced-reviews.zip") as z:
        with z.open("balanced-reviews.txt") as f:
            df = pd.read_csv(f, sep="\t", encoding="utf-16")
    return df[["review", "rating"]].dropna()


def clean(text):
    text = re.sub(r"[\u064B-\u0652\u0640]", "", str(text))  # diacritics, tatweel
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\u0621-\u064A\s]", " ", text)  # keep Arabic letters only
    return re.sub(r"\s+", " ", text).strip()


def main():
    df = load_data()
    df["text"] = df["review"].apply(clean)
    df["label"] = (df["rating"] > 3).astype(int)  # 1,2 = negative | 4,5 = positive
    df = df[df["text"] != ""].drop_duplicates(subset="text")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    print(f"Reviews used: {len(df)}")
    print(classification_report(y_test, pred, target_names=["negative", "positive"], digits=3))
    print(confusion_matrix(y_test, pred))
    joblib.dump(model, "model.joblib")

    for sample in ["الفندق نظيف والموظفين محترمين جدا", "الغرفه وحشه والخدمه سيئه"]:
        label = "positive" if model.predict([clean(sample)])[0] else "negative"
        print(sample, "->", label)


if __name__ == "__main__":
    main()