# Classificação de desempenho escolar e prontidão para testes

## Objetivo

Este projeto usa aprendizagem automática para classificar o desempenho de alunos e prever se estão **prontos para um teste** (`test_ready = 1`) ou **não** (`test_ready = 0`), com base em hábitos de estudo, presenças, sono, stress e resultados anteriores.

## Variáveis do conjunto de dados

| Variável | Descrição |
|----------|-----------|
| `study_hours_per_week` | Horas de estudo por semana |
| `attendance_rate` | Taxa de presenças (%) |
| `homework_completion_rate` | Taxa de conclusão dos trabalhos de casa (%) |
| `sleep_hours` | Horas de sono por dia (média) |
| `stress_level` | Nível de stress (escala 1–5) |
| `previous_test_score` | Resultado no teste anterior (0–100) |
| `test_ready` | Alvo: 1 se o aluno se considera pronto / bom desempenho esperado; 0 caso contrário |

Se o ficheiro `dataset/student_data.csv` não existir, o programa de treino gera automaticamente um conjunto sintético com **pelo menos 200 alunos** (por omissão 250).

## Algoritmos

- **Regressão logística** (com normalização das variáveis)
- **Random Forest**
- **Naive Bayes gaussiano**

Após o treino, os modelos são avaliados com **precisão (accuracy)**, **matriz de confusão** e **relatório de classificação**. O programa compara os três e guarda o melhor em `models/best_model.joblib`.

## Como executar

1. Crie um ambiente virtual (recomendado) e instale dependências:

```bash
cd student-performance-ai
pip install -r requirements.txt
```

2. Treinar modelos e gerar (se necessário) o CSV:

```bash
python train_model.py
```

3. Análise exploratória, estatísticas e gráficos (histogramas e mapa de calor de correlações):

```bash
python analysis.py
```

As figuras ficam em `output/histogramas.png` e `output/heatmap_correlacao.png`.

## Como testar predições

**Modo interativo** (pergunta os valores ou usa exemplos por omissão):

```bash
python predict_student.py
```

**Uso programático** noutro script Python:

```python
from predict_student import prever_aluno, interpretar

pred, probs = prever_aluno(
    study_hours=6,
    attendance=90,
    homework_completion=85,
    sleep_hours=7,
    stress_level=3,
    previous_test_score=78,
)
print(pred, interpretar(pred))
```

Execute sempre `train_model.py` antes da primeira predição, para criar `models/best_model.joblib`.
