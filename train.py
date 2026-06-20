from __future__ import annotations

import io
import urllib.request
import re
import string
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATASET_PATH = DATA_DIR / "spam.csv"
MODEL_PATH = MODELS_DIR / "spam_pipeline.pkl"
PUBLIC_DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def clean_text(text: str) -> str:
    """Normalize text for spam classification."""
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Make sure data/spam.csv exists."
        )

    data = pd.read_csv(path)
    expected_columns = {"label", "message"}
    if not expected_columns.issubset(data.columns):
        raise ValueError(
            "Dataset must contain 'label' and 'message' columns."
        )

    return data[["label", "message"]].dropna().copy()


def download_public_dataset(target_path: Path) -> pd.DataFrame:
    """Download the UCI SMS Spam Collection and cache it as CSV."""
    with urllib.request.urlopen(PUBLIC_DATASET_URL) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        with archive.open("SMSSpamCollection") as raw_file:
            rows = []
            for raw_line in raw_file:
                line = raw_line.decode("utf-8", errors="ignore").rstrip("\n")
                if not line.strip():
                    continue

                if "\t" not in line:
                    continue

                label, message = line.split("\t", 1)
                rows.append({"label": label.strip(), "message": message.strip()})

    data = pd.DataFrame(rows)
    if data.empty:
        raise ValueError("Downloaded dataset is empty or could not be parsed.")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(target_path, index=False)
    return data


def prepare_data(data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    label_map = {"ham": 0, "spam": 1}
    data = data[data["label"].isin(label_map)].copy()
    data["label"] = data["label"].map(label_map)
    data["message"] = data["message"].astype(str).map(clean_text)
    return data["message"], data["label"]


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            ("model", MultinomialNB()),
        ]
    )


def main() -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        try:
            data = download_public_dataset(DATASET_PATH)
            print(f"Downloaded public dataset from {PUBLIC_DATASET_URL}")
        except Exception as download_error:
            print(f"Dataset download failed, using cached file if available: {download_error}")
            data = load_dataset(DATASET_PATH)

        messages, labels = prepare_data(data)

        if len(data) < 10:
            raise ValueError("Dataset is too small. Add more labeled messages before training.")

        X_train, X_test, y_train, y_test = train_test_split(
            messages,
            labels,
            test_size=0.2,
            random_state=42,
            stratify=labels,
        )

        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)

        print("Model Evaluation Metrics")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))
        print("Classification Report:")
        print(classification_report(y_test, predictions, target_names=["ham", "spam"], zero_division=0))

        joblib.dump(pipeline, MODEL_PATH)
        print(f"Saved trained pipeline to {MODEL_PATH}")

    except FileNotFoundError as error:
        print(f"File error: {error}")
    except Exception as error:
        print(f"Training failed: {error}")


if __name__ == "__main__":
    main()