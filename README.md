# EEL891 — Classificador de Aprovação de Crédito

Projeto da disciplina EEL891 (Introdução ao Aprendizado de Máquina) — UFRJ — 2026-2

## Objetivo

Construir um classificador binário para prever se um solicitante de crédito será bom pagador (`inadimplente = 0`) ou ficará inadimplente (`inadimplente = 1`), usando dados históricos de 20.000 solicitações e 5.000 registros de teste.

## Competição Kaggle

`eel-891-2026-02-trabalho-1` *https://www.kaggle.com/competitions/eel-891-2026-02-trabalho-1-edicao-2/overview*

## Estrutura

```text
data/        -> Dados CSV brutos e dicionário de dados
src/         -> Scripts Python do pipeline (EDA, engenharia de atributos, treino)
artifacts/   -> Figuras geradas, predições OOF, métricas e relatório final
submissions/ -> Arquivos de submissão ao Kaggle (Stacking v3 e Ensemble v4)
