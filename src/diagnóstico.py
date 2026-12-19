import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
import lightgbm as lgb
from catboost import CatBoostClassifier

t0 = time.time()

train = pd.read_csv("conjunto_de_treinamento.csv")
test = pd.read_csv("conjunto_de_teste.csv")

ID_COL = "id_solicitante"
TARGET = "inadimplente"

# ==========================================
# 1. VERIFICAÇÃO DE DRIFT TEMPORAL NOS BLOCOS DE ID
# ==========================================
print("=== TAXA DE INADIMPLÊNCIA POR BLOCO SEQUENCIAL DE ID ===")
train["bloco_id"] = pd.cut(train[ID_COL], bins=[0, 5000, 10000, 15000, 20000], labels=["01-05k", "05-10k", "10-15k", "15-20k"])
print(train.groupby("bloco_id")[TARGET].agg(["count", "mean"]))
train.drop(columns=["bloco_id"], inplace=True)

# ==========================================
# 2. PREPARAÇÃO LIMPA E ADVERSARIAL VALIDATION
# ==========================================
y = train[TARGET].values
df = pd.concat([train.drop(columns=[TARGET]), test], axis=0, ignore_index=True)

cols_drop = ["grau_instrucao", "possui_telefone_celular", "qtde_contas_bancarias_especiais"]
df.drop(columns=[c for c in cols_drop if c in df.columns], inplace=True)

for c in df.select_dtypes(include=["object"]).columns:
    df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan, "XX": np.nan})

df["sexo"] = df["sexo"].fillna("N")
for c in ["possui_telefone_residencial", "vinculo_formal_com_empresa", "possui_telefone_trabalho"]:
    df[c] = (df[c] == "Y").astype(int)

df["local_onde_reside"] = pd.to_numeric(df["local_onde_reside"], errors="coerce").fillna(-1).astype(int)
df["local_onde_trabalha"] = pd.to_numeric(df["local_onde_trabalha"], errors="coerce").fillna(-1).astype(int)
df["cep_reside_1dig"] = (df["local_onde_reside"] // 100).astype(str)

# Engenharia de atributos essenciais (sem alta cardinalidade ruidosa)
df["renda_total"] = df["renda_mensal_regular"].clip(lower=0) + df["renda_extra"].clip(lower=0)
df["log_renda_total"] = np.log1p(df["renda_total"])
df["log_renda_per_capita"] = np.log1p(df["renda_total"] / (df["qtde_dependentes"] + 1.0))
df["tem_renda_extra"] = (df["renda_extra"] > 0).astype(int)
df["tem_patrimonio"] = (df["valor_patrimonio_pessoal"] > 0).astype(int)
df["log_patrimonio"] = np.log1p(df["valor_patrimonio_pessoal"].clip(lower=0))

cartao_cols = ["possui_cartao_visa", "possui_cartao_mastercard", "possui_cartao_diners", "possui_cartao_amex", "possui_outros_cartoes"]
df["total_cartoes"] = df[cartao_cols].sum(axis=1)
df["indice_bancarizacao"] = df["total_cartoes"] + df["qtde_contas_bancarias"] + df["possui_carro"] + df["tem_patrimonio"]
df["razao_tempo_resid_idade"] = (df["meses_na_residencia"] / 12.0) / (df["idade"] + 1.0)
df["tem_companheiro_info"] = (~df["profissao_companheiro"].isnull() | ~df["grau_instrucao_companheiro"].isnull()).astype(int)
df["nasceu_onde_reside"] = (df["estado_onde_nasceu"] == df["estado_onde_reside"]).astype(int)
df["trabalha_onde_reside_uf"] = (df["estado_onde_trabalha"] == df["estado_onde_reside"]).astype(int)
df["informou_estado_trabalho"] = (~df["estado_onde_trabalha"].isnull()).astype(int)
df["informou_profissao"] = (~df["profissao"].isnull()).astype(int)
df["total_nulos_linha"] = df.isnull().sum(axis=1)

# Adversarial Validation: Treino (0) vs Teste (1)
adv_y = np.array([0]*len(train) + [1]*len(test))
adv_X = df.drop(columns=[ID_COL]).copy()
cat_adv = adv_X.select_dtypes(include=["object"]).columns.tolist()
for c in cat_adv:
    adv_X[c] = adv_X[c].fillna("MISSING").astype("category")

adv_model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42, verbose=-1)
skf_adv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
adv_preds = np.zeros(len(adv_X))
for tr, va in skf_adv.split(adv_X, adv_y):
    adv_model.fit(adv_X.iloc[tr], adv_y[tr])
    adv_preds[va] = adv_model.predict_proba(adv_X.iloc[va])[:, 1]

print(f"\n=== ADVERSARIAL VALIDATION AUC (Treino vs Teste): {roc_auc_score(adv_y, adv_preds):.4f} ===")
imp = pd.Series(adv_model.feature_importances_, index=adv_X.columns).sort_values(ascending=False).head(10)
print("Top 10 colunas que mais mudam entre Treino e Teste:")
print(imp)

# ==========================================
# 3. VALIDAÇÃO TEMPORAL (BLOCO FINAL 15k-20k) + MODELO ROBUSTO
# ==========================================
# Remove colunas de altíssima cardinalidade que causam overfitting no CV aleatório
drop_high_card = ["local_onde_reside", "local_onde_trabalha", "codigo_area_telefone_trabalho"]
df_clean = df.drop(columns=[ID_COL] + drop_high_card).copy()

cat_cols = [
    "produto_solicitado", "dia_vencimento", "forma_envio_solicitacao",
    "tipo_endereco", "sexo", "estado_civil", "nacionalidade",
    "estado_onde_nasceu", "estado_onde_reside", "codigo_area_telefone_residencial",
    "tipo_residencia", "estado_onde_trabalha",
    "profissao", "ocupacao", "profissao_companheiro", "grau_instrucao_companheiro",
    "cep_reside_1dig"
]
for c in cat_cols:
    df_clean[c] = df_clean[c].fillna("MISSING").astype(str)

X_all = df_clean.iloc[:len(train)].copy()
X_test = df_clean.iloc[len(train):].copy()

# Validação Temporal: Treina nos primeiros 15.000, valida nos últimos 5.000 (simula o teste 20k-25k!)
X_tr_time, y_tr_time = X_all.iloc[:15000], y[:15000]
X_va_time, y_va_time = X_all.iloc[15000:], y[15000:]

cb_time = CatBoostClassifier(
    iterations=1200, learning_rate=0.025, depth=5, l2_leaf_reg=15.0,
    max_ctr_complexity=1, eval_metric="Logloss", random_seed=42, verbose=False
)
cb_time.fit(X_tr_time, y_tr_time, cat_features=cat_cols, eval_set=(X_va_time, y_va_time), early_stopping_rounds=80, verbose=False)
preds_time = cb_time.predict_proba(X_va_time)[:, 1]
print(f"\n=== VALIDAÇÃO TEMPORAL (Treino 1-15k -> Validação 15k-20k) ===")
print(f"Acurácia Temporal (th=0.50): {accuracy_score(y_va_time, (preds_time >= 0.50).astype(int)):.5f} | AUC: {roc_auc_score(y_va_time, preds_time):.5f}")

# Treinamento Final 5-Fold com Regularização Forte + Regressão Logística WoE/One-Hot
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_cb = np.zeros(len(X_all))
oof_lr = np.zeros(len(X_all))
test_cb = np.zeros(len(X_test))
test_lr = np.zeros(len(X_test))

num_cols = [c for c in X_all.columns if c not in cat_cols]

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y)):
    # CatBoost raso e bem regularizado (evita decorar ruído do passado)
    cb = CatBoostClassifier(
        iterations=1500, learning_rate=0.025, depth=5, l2_leaf_reg=15.0,
        subsample=0.8, max_ctr_complexity=1, one_hot_max_size=20,
        eval_metric="Logloss", random_seed=42 + fold, thread_count=-1, verbose=False
    )
    cb.fit(X_all.iloc[tr_idx], y[tr_idx], cat_features=cat_cols, eval_set=(X_all.iloc[va_idx], y[va_idx]), early_stopping_rounds=80, verbose=False)
    oof_cb[va_idx] = cb.predict_proba(X_all.iloc[va_idx])[:, 1]
    test_cb += cb.predict_proba(X_test)[:, 1] / 5.0

    # Regressão Logística com One-Hot limpo (Excelente generalização fora da amostra)
    med = X_all[num_cols].iloc[tr_idx].median().fillna(0)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_all[num_cols].iloc[tr_idx].fillna(med))
    X_va_s = scaler.transform(X_all[num_cols].iloc[va_idx].fillna(med))
    X_te_s = scaler.transform(X_test[num_cols].fillna(med))

    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=25)
    X_tr_o = ohe.fit_transform(X_all[cat_cols].iloc[tr_idx])
    X_va_o = ohe.transform(X_all[cat_cols].iloc[va_idx])
    X_te_o = ohe.transform(X_test[cat_cols])

    lr = LogisticRegression(C=0.03, max_iter=500)
    lr.fit(hstack([X_tr_s, X_tr_o]), y[tr_idx])
    oof_lr[va_idx] = lr.predict_proba(hstack([X_va_s, X_va_o]))[:, 1]
    test_lr += lr.predict_proba(hstack([X_te_s, X_te_o]))[:, 1] / 5.0

oof_mix = 0.65 * oof_cb + 0.35 * oof_lr
test_mix = 0.65 * test_cb + 0.35 * test_lr

print(f"\n=== RESULTADOS MODELO GENERALISTA (CV 5-FOLDS) ===")
print(f"CatBoost Regularizado -> Acurácia: {accuracy_score(y, (oof_cb >= 0.5).astype(int)):.5f} | AUC: {roc_auc_score(y, oof_cb):.5f}")
print(f"Regressão Logística   -> Acurácia: {accuracy_score(y, (oof_lr >= 0.5).astype(int)):.5f} | AUC: {roc_auc_score(y, oof_lr):.5f}")
print(f"Ensemble Generalista  -> Acurácia: {accuracy_score(y, (oof_mix >= 0.5).astype(int)):.5f} | AUC: {roc_auc_score(y, oof_mix):.5f}")

pd.DataFrame({ID_COL: test[ID_COL], TARGET: (test_mix >= 0.50).astype(int)}).to_csv("submissao_generalista.csv", index=False)
print(f"\nConcluído em {time.time() - t0:.1f}s! Arquivo 'submissao_generalista.csv' gerado.")