import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OrdinalEncoder
import lightgbm as lgb

# ==========================================
# 1. CARREGAMENTO DOS ARQUIVOS
# ==========================================
train = pd.read_csv("conjunto_de_treinamento.csv")
test = pd.read_csv("conjunto_de_teste.csv")
sample_sub = pd.read_csv("exemplo_arquivo_respostas.csv")

print("=== DICIONÁRIO DE DADOS ===")
try:
    dic = pd.read_excel("dicionario_de_dados.xlsx")
    print(dic.to_string(index=False))
except Exception as e:
    print(f"Não foi possível ler dicionario_de_dados.xlsx: {e}")

print("\n=== FORMATO DA SUBMISSÃO (exemplo_arquivo_respostas.csv) ===")
print(sample_sub.head(3))
print("Colunas submissão:", sample_sub.columns.tolist())

# ==========================================
# 2. DIAGNÓSTICO DO DATASET
# ==========================================
ID_COL = sample_sub.columns[0]
TARGET = sample_sub.columns[1]

print(f"\nShape Treino: {train.shape} | Shape Teste: {test.shape}")
print(f"ID_COL: '{ID_COL}' | TARGET: '{TARGET}'")

print("\nDistribuição da variável alvo:")
print(train[TARGET].value_counts(dropna=False))
print(train[TARGET].value_counts(normalize=True).round(4))

print("\n=== RESUMO DOS ATRIBUTOS ===")
features = [c for c in test.columns if c != ID_COL]
resumo = pd.DataFrame({
    "tipo": train[features].dtypes,
    "nulos_treino_%": (train[features].isnull().mean() * 100).round(2),
    "nulos_teste_%": (test[features].isnull().mean() * 100).round(2),
    "unicos_treino": train[features].nunique(),
    "exemplo_valor": train[features].iloc[0]
})
print(resumo.to_string())

# ==========================================
# 3. BASELINE RÁPIDO (5-FOLD STRATIFIED CV)
# ==========================================
X = train[features].copy()
y = train[TARGET].copy()
X_test = test[features].copy()

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
if cat_cols:
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
    X_test[cat_cols] = encoder.transform(X_test[cat_cols].astype(str))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        random_state=42 + fold,
        verbose=-1
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    oof_preds[val_idx] = model.predict_proba(X_va)[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / skf.n_splits

acc_baseline = accuracy_score(y, (oof_preds >= 0.5).astype(int))
print(f"\n>>> ACURÁCIA BASELINE (CV 5-folds): {acc_baseline:.5f} ({acc_baseline*100:.2f}%)")

sub = pd.DataFrame({
    ID_COL: test[ID_COL],
    TARGET: (test_preds >= 0.5).astype(int)
})
sub.to_csv("submissao_baseline.csv", index=False)
print("Arquivo 'submissao_baseline.csv' salvo com sucesso.")