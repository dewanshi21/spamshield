
import csv
import io
import json
import zipfile
import urllib.request
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# Project folders
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

DATA_FILE = DATA_DIR / "SMSSpamCollection"

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/"
    "228/sms+spam+collection.zip"
)


# Download dataset
def download_dataset():

    if DATA_FILE.exists():
        print("Dataset already exists!")
        return

    print("Downloading SMS dataset...")

    with urllib.request.urlopen(DATA_URL) as response:
        zip_data = response.read()

    with zipfile.ZipFile(io.BytesIO(zip_data)) as archive:
        DATA_FILE.write_bytes(
            archive.read("SMSSpamCollection")
        )

    print("Dataset downloaded successfully!")


# Train machine learning model
def train_model():

    download_dataset()

    print("\nLoading dataset...")

    df = pd.read_csv(
        DATA_FILE,
        sep="\t",
        header=None,
        names=["label", "message"],
        quoting=csv.QUOTE_NONE,
        encoding="utf-8"
    )

    df = df.dropna()
    df = df.drop_duplicates(subset="message")

    X = df["message"].astype(str)
    y = df["label"]

    print("Total messages:", len(df))

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining Naive Bayes model...")

    # Create ML pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2
            )
        ),
        (
            "classifier",
            MultinomialNB()
        )
    ])

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    print("\n========== MODEL RESULTS ==========")

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Save trained model
    model_path = MODEL_DIR / "spam_model.pkl"

    joblib.dump(model, model_path)

    # Save evaluation metrics
    metrics = {
        "model": "Multinomial Naive Bayes",
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }

    metrics_path = MODEL_DIR / "metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n===================================")
    print("MODEL TRAINING COMPLETED!")
    print("Model saved:", model_path)
    print("Metrics saved:", metrics_path)
    print("===================================")


if __name__ == "__main__":
    train_model()
