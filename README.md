# EEL891 — Classificador de Aprovação de Crédito
# Classificador de Aprovação de Crédito

Projeto desenvolvido para a disciplina **Introdução ao Aprendizado de Máquina (EEL891)** da **Escola Politécnica — Universidade Federal do Rio de Janeiro (UFRJ)**.

O objetivo é prever o risco de inadimplência (`inadimplente = 0` para bom pagador e `inadimplente = 1` para mau pagador) em solicitações de crédito previamente aprovadas, utilizando um pipeline de validação cruzada sem vazamento (*zero leakage*), engenharia de atributos contextuais e combinação de modelos heterogêneos.

---

## Estrutura do Repositório

```text
classificador-aprovacao-credito/
├── data/
│   ├── raw/
│   │   ├── conjunto_de_treinamento.csv
│   │   ├── conjunto_de_teste.csv
│   │   └── dicionario_de_dados.xlsx
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   ├── config.py                  # Sementes (random_state=42), caminhos, folds e hiperparâmetros
│   ├── eda.py                     # Diagnóstico de nulos, outliers e Adversarial Validation
│   ├── preprocessing.py           # Limpeza de colunas degeneradas, sentinelas e log1p
│   ├── feature_engineering.py     # Atributos financeiros, bancarização, CEP e agregações regionais
│   ├── encoding.py                # Frequency Encoding e Nested Out-of-Fold Target Encoding
│   ├── train_stacking_v3.py       # 6 modelos-base + Meta-LogReg (7-fold CV)
│   ├── train_ensemble_v4.py       # CatBoost + LightGBM + XGBoost ponderado (5-fold CV)
│   └── utils.py                   # Funções de avaliação (Acurácia, ROC-AUC) e geração de gráficos
│
├── artifacts/
│   ├── figures/
│   │   ├── 01_estabilidade_alvo_adversarial.png
│   │   ├── 02_feature_importance_catboost.png
│   │   ├── 03_desempenho_stacking_v3.png
│   │   └── 04_evolucao_acuracia_iteracoes.png
│   ├── oof/                       # Predições out-of-fold salvas (.npy / .csv)
│   ├── reports/
│   │   └── relatorio_final.pdf
│   └── metrics.json               # Resumo de Acurácia e ROC-AUC por iteração
│
├── submissions/
│   ├── submissao_stacking_v3.csv  # Maior acurácia em CV (61,32%)
│   └── submissao_ensemble_v4.csv  # Maior ROC-AUC em CV (0,6558)
│
├── .gitignore
├── requirements.txt
└── README.md
