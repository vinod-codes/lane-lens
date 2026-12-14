"""
Predict the lane for a job posting with the trained lane-lens model.

Usage:
    python scripts/predict.py "Digital Marketing Executive" --company Practo --location Bengaluru
    python scripts/predict.py "DevOps Engineer"
    python scripts/predict.py --interactive

The model file (model.joblib) must exist — run scripts/train.py first.
"""

import argparse
import joblib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE.parent / "model.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit(
            f"Model file not found: {MODEL_PATH}\nRun: python scripts/train.py"
        )
    return joblib.load(MODEL_PATH)


def predict(model, title: str, company: str = "", location: str = "") -> None:
    text = f"{title} | {company} | {location}"
    probs = model.predict_proba([text])[0]
    labels = list(model.classes_)
    ranked = sorted(zip(labels, probs), key=lambda p: p[1], reverse=True)
    best_label, best_prob = ranked[0]
    print(f"\nTitle:    {title}")
    if company:
        print(f"Company:  {company}")
    if location:
        print(f"Location: {location}")
    print(f"\nPredicted lane: {best_label}  (confidence {best_prob:.1%})")
    print("All lanes:")
    for label, prob in ranked:
        print(f"  {label:<12} {prob:.1%}")


def main():
    parser = argparse.ArgumentParser(description="Predict the lane of a job posting.")
    parser.add_argument("title", nargs="?", help="Job title, e.g. 'SEO Executive'")
    parser.add_argument("--company", default="", help="Company name (optional)")
    parser.add_argument("--location", default="", help="Location (optional)")
    parser.add_argument("--interactive", action="store_true",
                        help="Keep asking for titles until you type 'quit'")
    args = parser.parse_args()

    model = load_model()

    if args.interactive:
        print("lane-lens — type a job title, get its lane (type 'quit' to stop).")
        while True:
            title = input("\nJob title: ").strip()
            if title.lower() in ("quit", "exit", "q"):
                break
            if title:
                predict(model, title)
        return

    if not args.title:
        parser.error("give a job title, or use --interactive")
    predict(model, args.title, args.company, args.location)


if __name__ == "__main__":
    main()
