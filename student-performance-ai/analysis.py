import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "student_data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

FEATURES = [
    "study_hours_per_week",
    "attendance_rate",
    "homework_completion_rate",
    "sleep_hours",
    "stress_level",
    "previous_test_score",
]
TARGET = "test_ready"


def ensure_dataset_minimal():
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(
            "Ficheiro em falta. Execute: python train_model.py"
        )


def main():
    ensure_dataset_minimal()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (10, 6)

    df = pd.read_csv(DATA_PATH)
    print("Dimensão do conjunto:", df.shape)
    print("\nPrimeiras linhas:")
    print(df.head())
    print("\nTipos de dados:")
    print(df.dtypes)
    print("\nValores em falta por coluna:")
    print(df.isna().sum())
    print("\nEstatísticas descritivas:")
    print(df.describe())

    numeric_cols = FEATURES + [TARGET]
    fig_hist, axes = plt.subplots(3, 3, figsize=(14, 12))
    axes = axes.ravel()
    for i, col in enumerate(numeric_cols):
        ax = axes[i]
        sns.histplot(df[col], kde=True, ax=ax, color="steelblue")
        ax.set_title(col)
    for j in range(len(numeric_cols), len(axes)):
        axes[j].set_visible(False)
    fig_hist.tight_layout()
    hist_path = os.path.join(OUTPUT_DIR, "histogramas.png")
    fig_hist.savefig(hist_path, dpi=150)
    print(f"\nHistogramas guardados em: {hist_path}")

    corr = df[numeric_cols].corr()
    print("\nMatriz de correlação:")
    print(corr.round(4))

    fig_cm, ax_cm = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        ax=ax_cm,
        linewidths=0.5,
    )
    ax_cm.set_title("Mapa de calor — correlação entre variáveis")
    fig_cm.tight_layout()
    heat_path = os.path.join(OUTPUT_DIR, "heatmap_correlacao.png")
    fig_cm.savefig(heat_path, dpi=150)
    print(f"Mapa de calor guardado em: {heat_path}")

    plt.close("all")


if __name__ == "__main__":
    main()
