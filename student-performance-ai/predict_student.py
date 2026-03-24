import os

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")


def carregar_modelo():
    if not os.path.isfile(BUNDLE_PATH):
        raise FileNotFoundError(
            "Modelo não encontrado. Execute primeiro: python train_model.py"
        )
    return joblib.load(BUNDLE_PATH)


def prever_aluno(
    study_hours,
    attendance,
    homework_completion,
    sleep_hours,
    stress_level,
    previous_test_score,
):
    bundle = carregar_modelo()
    model = bundle["model"]
    features = bundle["features"]
    linha = pd.DataFrame(
        [
            {
                "study_hours_per_week": study_hours,
                "attendance_rate": attendance,
                "homework_completion_rate": homework_completion,
                "sleep_hours": sleep_hours,
                "stress_level": stress_level,
                "previous_test_score": previous_test_score,
            }
        ],
        columns=features,
    )
    pred = int(model.predict(linha)[0])
    probs = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(linha)[0]
    return pred, probs


def interpretar(pred):
    if pred == 1:
        return "Pronto para o teste (desempenho favorável esperado)."
    return "Não está pronto para o teste (desempenho favorável menos provável)."


def main():
    bundle = carregar_modelo()
    print("Modelo carregado. Introduza os dados do aluno (Enter para usar exemplo).")
    try:
        sh = input("Horas de estudo por semana [6]: ").strip()
        study_hours = float(sh) if sh else 6.0
        at = input("Taxa de presenças % [90]: ").strip()
        attendance = float(at) if at else 90.0
        hw = input("Taxa de conclusão de trabalhos de casa % [85]: ").strip()
        homework_completion = float(hw) if hw else 85.0
        sl = input("Horas de sono [7]: ").strip()
        sleep_hours = float(sl) if sl else 7.0
        st = input("Nível de stress (1-5) [3]: ").strip()
        stress_level = int(st) if st else 3
        pt = input("Nota do teste anterior [78]: ").strip()
        previous_test_score = float(pt) if pt else 78.0
    except (ValueError, EOFError):
        study_hours = 6.0
        attendance = 90.0
        homework_completion = 85.0
        sleep_hours = 7.0
        stress_level = 3
        previous_test_score = 78.0
        print("Valores por omissão aplicados.")

    pred, probs = prever_aluno(
        study_hours,
        attendance,
        homework_completion,
        sleep_hours,
        stress_level,
        previous_test_score,
    )
    print(f"\nPredição test_ready: {pred}")
    print(interpretar(pred))
    if probs is not None:
        classes = getattr(bundle["model"], "classes_", np.array([0, 1]))
        rotulos = [f"classe {c}" for c in classes]
        for r, p in zip(rotulos, probs):
            print(f"  {r}: {p:.4f}")


if __name__ == "__main__":
    main()
