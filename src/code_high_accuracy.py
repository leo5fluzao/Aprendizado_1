import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

t0 = time.time()

# ==========================================
# 1. CARREGAMENTO E LIMPEZA RIGOROSA
# ==========================================
train = pd.read_csv("conjunto_de_treinamento.csv")
test = pd.read_csv("conjunto_de_teste.csv")

ID_COL = "id_solicitante"
TARGET = "inadimplente"

y = train[TARGET].values
df = pd.concat([train.drop(columns=[TARGET]), test], axis=0, ignore_index=True)

# Remove colunas quebradas/duplicadas conforme dicionário de dados
cols_drop = ["grau_instrucao", "possui_telefone_celular", "qtde_contas_bancarias_especiais"]
df.drop(columns=[c for c in cols_drop if c in df.columns], inplace=True)

# Limpa strings vazias (' ' ou '') substituindo por NaN
obj_cols = df.select_dtypes(include=["object"]).columns
for c in obj_cols:
    df[c] = df[c].astype(str).str.strip()
    df[c] = df[c].replace({"": np.nan, "nan": np.nan, "None": np.nan, "XX": np.nan})

df["sexo"] = df["sexo"].fillna("N")

yn_cols = ["possui_telefone_residencial", "vinculo_formal_com_empresa", "possui_telefone_trabalho"]
for c in yn_cols:
    df[c] = (df[c] == "Y").astype(int)

df["local_onde_reside"] = pd.to_numeric(df["local_onde_reside"], errors="coerce").fillna(-1).astype(int)
df["local_onde_trabalha"] = pd.to_numeric(df["local_onde_trabalha"], errors="coerce").fillna(-1).astype(int)
df["cep_reside_1dig"] = (df["local_onde_reside"] // 100).astype(int)
df["cep_reside_2dig"] = (df["local_onde_reside"] // 10).astype(int)

# ==========================================
# 2. ENGENHARIA DE ATRIBUTOS REFINADA
# ==========================================
df["renda_mensal_regular"] = df["renda_mensal_regular"].clip(lower=0)
df["renda_extra"] = df["renda_extra"].clip(lower=0)
df["valor_patrimonio_pessoal"] = df["valor_patrimonio_pessoal"].clip(lower=0)

df["renda_total"] = df["renda_mensal_regular"] + df["renda_extra"]
df["tem_renda_extra"] = (df["renda_extra"] > 0).astype(int)
df["razao_renda_extra"] = df["renda_extra"] / (df["renda_total"] + 1.0)
df["renda_per_capita"] = df["renda_total"] / (df["qtde_dependentes"] + 1.0)

df["tem_patrimonio"] = (df["valor_patrimonio_pessoal"] > 0).astype(int)
df["razao_patrimonio_renda"] = df["valor_patrimonio_pessoal"] / (df["renda_total"] * 12.0 + 1.0)

for c in ["renda_mensal_regular", "renda_total", "renda_per_capita", "valor_patrimonio_pessoal"]:
    df[f"log_{c}"] = np.log1p(df[c])

# Cartões e bancarização
cartao_cols = [
    "possui_cartao_visa", "possui_cartao_mastercard",
    "possui_cartao_diners", "possui_cartao_amex", "possui_outros_cartoes"
]
df["total_cartoes"] = df[cartao_cols].sum(axis=1)
df["tem_algum_cartao"] = (df["total_cartoes"] > 0).astype(int)
df["indice_bancarizacao"] = df["total_cartoes"] + df["qtde_contas_bancarias"] + df["possui_carro"] + df["tem_patrimonio"]

# Estabilidade e demografia
df["idade_inicio_residencia"] = (df["idade"] - (df["meses_na_residencia"] / 12.0)).clip(lower=0)
df["razao_tempo_resid_idade"] = (df["meses_na_residencia"] / 12.0) / (df["idade"] + 1.0)
df["tem_meses_trabalho"] = (df["meses_no_trabalho"] > 0).astype(int)
df["tem_companheiro_info"] = (~df["profissao_companheiro"].isnull() | ~df["grau_instrucao_companheiro"].isnull()).astype(int)

# Consistência geográfica e cadastral
df["nasceu_onde_reside"] = (df["estado_onde_nasceu"] == df["estado_onde_reside"]).astype(int)
df["trabalha_onde_reside_uf"] = (df["estado_onde_trabalha"] == df["estado_onde_reside"]).astype(int)
df["trabalha_onde_reside_cep"] = (
    (df["local_onde_trabalha"] == df["local_onde_reside"]) & (df["local_onde_reside"] > 0)
).astype(int)
df["informou_estado_trabalho"] = (~df["estado_onde_trabalha"].isnull()).astype(int)
df["informou_profissao"] = (~df["profissao"].isnull()).astype(int)
df["total_nulos_linha"] = df.isnull().sum(axis=1)

# Faixas categóricas de idade e renda
df["faixa_idade"] = pd.cut(
    df["idade"], bins=[0, 24, 32, 42, 55, 120],
    labels=["18-24", "25-32", "33-42", "43-55", "56+"]
).astype(str)
df["faixa_renda"] = pd.qcut(df["renda_total"], q=6, labels=False, duplicates="drop").astype(str)

# Ranking percentil da renda dentro do estado, produto, ocupação e faixa etária
for grp in ["estado_onde_reside", "produto_solicitado", "ocupacao", "faixa_idade"]:
    df[f"renda_pct_in_{grp}"] = df.groupby(grp)["renda_total"].rank(pct=True)

# ==========================================
# 3. CATEGÓRICAS E INTERAÇÕES DE ALTO SINAL
# ==========================================
base_cat_cols = [
    "produto_solicitado", "dia_vencimento", "forma_envio_solicitacao",
    "tipo_endereco", "sexo", "estado_civil", "nacionalidade",
    "estado_onde_nasceu", "estado_onde_reside", "codigo_area_telefone_residencial",
    "tipo_residencia", "estado_onde_trabalha", "codigo_area_telefone_trabalho",
    "profissao", "ocupacao", "profissao_companheiro", "grau_instrucao_companheiro",
    "local_onde_reside", "local_onde_trabalha", "cep_reside_1dig", "cep_reside_2dig",
    "faixa_idade", "faixa_renda"
]

for c in base_cat_cols:
    df[c] = df[c].fillna("MISSING").astype(str)

# Interações de 2 e 3 variáveis que definem perfis de risco de crédito
interactions = {
    "prod_envio": ["produto_solicitado", "forma_envio_solicitacao"],
    "prod_venc": ["produto_solicitado", "dia_vencimento"],
    "prod_envio_venc": ["produto_solicitado", "forma_envio_solicitacao", "dia_vencimento"],
    "uf_prod": ["estado_onde_reside", "produto_solicitado"],
    "uf_envio": ["estado_onde_reside", "forma_envio_solicitacao"],
    "prof_ocup": ["profissao", "ocupacao"],
    "civil_sexo": ["estado_civil", "sexo"],
    "civil_resid": ["estado_civil", "tipo_residencia"],
    "idade_renda": ["faixa_idade", "faixa_renda"],
    "prod_renda": ["produto_solicitado", "faixa_renda"],
    "tel_resid_area": ["possui_telefone_residencial", "codigo_area_telefone_residencial"],
}

inter_cols = []
for name, cols in interactions.items():
    df[name] = df[cols[0]].fillna("MISSING").astype(str)
    for col in cols[1:]:
        df[name] = df[name] + "_" + df[col].fillna("MISSING").astype(str)
    inter_cols.append(name)

all_cat_cols = base_cat_cols + inter_cols

# Frequency Encoding
for c in all_cat_cols:
    freq = df[c].value_counts()
    df[f"{c}_freq"] = df[c].map(freq).astype(int)

X = df.iloc[:len(train)].drop(columns=[ID_COL]).copy()
X_test = df.iloc[len(train):].drop(columns=[ID_COL]).copy()

X_enc = X.copy()
X_test_enc = X_test.copy()
oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_enc[all_cat_cols] = oe.fit_transform(X_enc[all_cat_cols])
X_test_enc[all_cat_cols] = oe.transform(X_test_enc[all_cat_cols])

# ==========================================
# 4. VALIDAÇÃO CRUZADA (7-FOLD) + 4 FAMÍLIAS DE MODELOS
# ==========================================
N_SPLITS = 7
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

oof_cat = np.zeros(len(X))
oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
oof_lr  = np.zeros(len(X))

test_cat = np.zeros(len(X_test))
test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))
test_lr  = np.zeros(len(X_test))

global_mean = y.mean()

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    f_t0 = time.time()
    X_tr_num, X_va_num, X_te_num = X_enc.iloc[tr_idx].copy(), X_enc.iloc[va_idx].copy(), X_test_enc.copy()
    X_tr_cat, X_va_cat, X_te_cat = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy(), X_test.copy()
    y_tr, y_va = y[tr_idx], y[va_idx]

    # Out-of-Fold Smoothed Target Encoding para todas as categóricas e interações
    for col in all_cat_cols:
        stats = pd.DataFrame({"key": X[col].iloc[tr_idx], "y": y_tr}).groupby("key")["y"].agg(["count", "mean"])
        smooth = (stats["count"] * stats["mean"] + 25.0 * global_mean) / (stats["count"] + 25.0)
        X_tr_num[f"{col}_te"] = X[col].iloc[tr_idx].map(smooth).fillna(global_mean).values
        X_va_num[f"{col}_te"] = X[col].iloc[va_idx].map(smooth).fillna(global_mean).values
        X_te_num[f"{col}_te"] = X_test[col].map(smooth).fillna(global_mean).values

    # 1) CatBoost (Principal)
    model_cat = CatBoostClassifier(
        iterations=1800,
        learning_rate=0.03,
        depth=7,
        l2_leaf_reg=10.0,
        random_strength=1.5,
        subsample=0.8,
        max_ctr_complexity=2,
        one_hot_max_size=10,
        eval_metric="Logloss",
        random_seed=42 + fold,
        thread_count=-1,
        verbose=False
    )
    model_cat.fit(
        X_tr_cat, y_tr,
        cat_features=all_cat_cols,
        eval_set=(X_va_cat, y_va),
        early_stopping_rounds=90,
        verbose=False
    )
    oof_cat[va_idx] = model_cat.predict_proba(X_va_cat)[:, 1]
    test_cat += model_cat.predict_proba(X_te_cat)[:, 1] / N_SPLITS

    # 2) LightGBM
    model_lgb = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.015,
        num_leaves=23,
        max_depth=5,
        min_child_samples=60,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=5.0,
        reg_lambda=10.0,
        random_state=42 + fold,
        n_jobs=-1,
        verbose=-1
    )
    model_lgb.fit(
        X_tr_num, y_tr,
        eval_set=[(X_va_num, y_va)],
        callbacks=[lgb.early_stopping(70, verbose=False)]
    )
    oof_lgb[va_idx] = model_lgb.predict_proba(X_va_num)[:, 1]
    test_lgb += model_lgb.predict_proba(X_te_num)[:, 1] / N_SPLITS

    # 3) XGBoost
    model_xgb = xgb.XGBClassifier(
        n_estimators=1500,
        learning_rate=0.015,
        max_depth=4,
        min_child_weight=40,
        subsample=0.75,
        colsample_bytree=0.6,
        reg_alpha=5.0,
        reg_lambda=10.0,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=70,
        random_state=42 + fold,
        n_jobs=-1
    )
    model_xgb.fit(
        X_tr_num, y_tr,
        eval_set=[(X_va_num, y_va)],
        verbose=False
    )
    oof_xgb[va_idx] = model_xgb.predict_proba(X_va_num)[:, 1]
    test_xgb += model_xgb.predict_proba(X_te_num)[:, 1] / N_SPLITS

    # 4) Regressão Logística L2 (Modelo Linear para diversidade real)
    lr_num_cols = [c for c in X_tr_num.columns if c not in all_cat_cols]
    medians = X_tr_num[lr_num_cols].median().fillna(0)
    X_tr_lr_num = X_tr_num[lr_num_cols].fillna(medians)
    X_va_lr_num = X_va_num[lr_num_cols].fillna(medians)
    X_te_lr_num = X_te_num[lr_num_cols].fillna(medians)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_lr_num)
    X_va_s = scaler.transform(X_va_lr_num)
    X_te_s = scaler.transform(X_te_lr_num)

    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=15)
    X_tr_o = ohe.fit_transform(X_tr_cat[all_cat_cols])
    X_va_o = ohe.transform(X_va_cat[all_cat_cols])
    X_te_o = ohe.transform(X_te_cat[all_cat_cols])

    model_lr = LogisticRegression(C=0.05, max_iter=500)
    model_lr.fit(hstack([X_tr_s, X_tr_o]), y_tr)
    oof_lr[va_idx] = model_lr.predict_proba(hstack([X_va_s, X_va_o]))[:, 1]
    test_lr += model_lr.predict_proba(hstack([X_te_s, X_te_o]))[:, 1] / N_SPLITS

    print(f"Fold {fold+1}/{N_SPLITS} concluído em {time.time() - f_t0:.1f}s")

# ==========================================
# 5. AVALIAÇÃO, OTIMIZAÇÃO DE PESOS E SUBMISSÃO
# ==========================================
print(f"\nTempo total: {time.time() - t0:.1f}s")
print("=== RESULTADOS OUT-OF-FOLD (CV 7-FOLDS) ===")
models = [("CatBoost", oof_cat), ("LightGBM", oof_lgb), ("XGBoost ", oof_xgb), ("LogReg  ", oof_lr)]
for name, oof in models:
    acc = accuracy_score(y, (oof >= 0.50).astype(int))
    auc = roc_auc_score(y, oof)
    print(f"{name} -> Acurácia: {acc:.5f} ({acc*100:.2f}%) | ROC-AUC: {auc:.5f}")

# Busca em grade fina pelos melhores pesos do ensemble no CV
best_acc = 0
best_weights = (0.55, 0.15, 0.15, 0.15)
for w_cat in np.arange(0.40, 0.85, 0.05):
    for w_lgb in np.arange(0.05, 0.35, 0.05):
        for w_xgb in np.arange(0.05, 0.35, 0.05):
            w_lr = round(1.0 - w_cat - w_lgb - w_xgb, 2)
            if w_lr < 0 or w_lr > 0.35:
                continue
            blend = w_cat * oof_cat + w_lgb * oof_lgb + w_xgb * oof_xgb + w_lr * oof_lr
            acc = accuracy_score(y, (blend >= 0.50).astype(int))
            if acc > best_acc:
                best_acc = acc
                best_weights = (w_cat, w_lgb, w_xgb, w_lr)

w_cat, w_lgb, w_xgb, w_lr = best_weights
oof_blend = w_cat * oof_cat + w_lgb * oof_lgb + w_xgb * oof_xgb + w_lr * oof_lr
test_blend = w_cat * test_cat + w_lgb * test_lgb + w_xgb * test_xgb + w_lr * test_lr

auc_blend = roc_auc_score(y, oof_blend)
print(f"\nMelhores pesos (Cat, LGB, XGB, LR): {best_weights}")
print(f">>> ENSEMBLE FINAL (Threshold 0.50) -> Acurácia: {best_acc:.5f} ({best_acc*100:.2f}%) | ROC-AUC: {auc_blend:.5f}")

pd.DataFrame({ID_COL: test[ID_COL], TARGET: (test_cat >= 0.50).astype(int)}).to_csv("submissao_catboost.csv", index=False)
pd.DataFrame({ID_COL: test[ID_COL], TARGET: (test_blend >= 0.50).astype(int)}).to_csv("submissao_ensemble_v2.csv", index=False)

print("Arquivos 'submissao_ensemble_v2.csv' e 'submissao_catboost.csv' gerados com sucesso!")