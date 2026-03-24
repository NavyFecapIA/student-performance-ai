import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "student_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
BUNDLE_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
META_PATH = os.path.join(MODELS_DIR, "model_meta.json")

FEATURES = [
    "study_hours_per_week",
    "attendance_rate",
    "homework_completion_rate",
    "sleep_hours",
    "stress_level",
    "previous_test_score",
]
TARGET = "test_ready"


def ensure_dataset(path: str, n_students: int = 250) -> None:
    if os.path.isfile(path):
        return
    rng = np.random.default_rng(42)
    study = rng.uniform(1.0, 12.0, n_students)
    attendance = rng.uniform(50.0, 100.0, n_students)
    homework = rng.uniform(40.0, 100.0, n_students)
    sleep = rng.uniform(4.0, 10.0, n_students)
    stress = rng.integers(1, 6, n_students)
    prev = rng.uniform(35.0, 100.0, n_students)
    z = (
        0.18 * study
        + 0.022 * attendance
        + 0.018 * homework
        + 0.12 * sleep
        - 0.22 * stress.astype(float)
        + 0.028 * prev
        - 6.0
    )
    p = 1.0 / (1.0 + np.exp(-z))
    noise = rng.normal(0, 0.12, n_students)
    ready = ((p + noise) >= 0.5).astype(int)
    df = pd.DataFrame(
        {
            "study_hours_per_week": study,
            "attendance_rate": attendance,
            "homework_completion_rate": homework,
            "sleep_hours": sleep,
            "stress_level": stress,
            "previous_test_score": prev,
            "test_ready": ready,
        }
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def evaluate(name: str, model, X_train, X_test, y_train, y_test) -> dict:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{name}")
    print(f"Precisão (accuracy): {acc:.4f}")
    print("Matriz de confusão:")
    print(confusion_matrix(y_test, y_pred))
    print("Relatório de classificação:")
    print(classification_report(y_test, y_pred, digits=4))
    return {"name": name, "model": model, "accuracy": float(acc)}


def main() -> None:
    ensure_dataset(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    if len(df) < 200:
        raise SystemExit(
            "O conjunto de dados deve ter pelo menos 200 alunos. "
            "Apague student_data.csv e execute novamente."
        )
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    os.makedirs(MODELS_DIR, exist_ok=True)

    pipe_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=2000, random_state=42),
            ),
        ]
    )
    rf = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    gnb = GaussianNB()

    results = []
    results.append(evaluate("Regressão Logística", pipe_lr, X_train, X_test, y_train, y_test))
    results.append(evaluate("Random Forest", rf, X_train, X_test, y_train, y_test))
    results.append(evaluate("Naive Bayes (Gaussiano)", gnb, X_train, X_test, y_train, y_test))

    best = max(results, key=lambda r: r["accuracy"])
    print("\n" + "=" * 60)
    print(
        f"Melhor algoritmo: {best['name']} "
        f"(precisão = {best['accuracy']:.4f})"
    )
    print("=" * 60)

    uses_scaler = isinstance(best["model"], Pipeline)
    bundle = {
        "model": best["model"],
        "features": FEATURES,
        "target_name": TARGET,
        "uses_scaler_pipeline": uses_scaler,
    }
    joblib.dump(bundle, BUNDLE_PATH)
    meta = {
        "melhor_algoritmo": best["name"],
        "precisao": best["accuracy"],
        "ficheiro_modelo": os.path.basename(BUNDLE_PATH),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\nModelo guardado em: {BUNDLE_PATH}")


if __name__ == "__main__":
    main()
