from __future__ import annotations

import re
import string
from pathlib import Path

import joblib


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_pipeline.pkl"


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run python train.py first."
        )
    return joblib.load(path)


def main() -> None:
    try:
        pipeline = load_model(MODEL_PATH)
        message = input("Enter message:\n").strip()

        if not message:
            print("Prediction: HAM")
            return

        processed_message = clean_text(message)
        prediction = pipeline.predict([processed_message])[0]
        label = "SPAM" if int(prediction) == 1 else "HAM"

        print(f"Prediction: {label}")

    except FileNotFoundError as error:
        print(f"File error: {error}")
    except Exception as error:
        print(f"Prediction failed: {error}")


if __name__ == "__main__":
    main()