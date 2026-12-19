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

train = pd.read_csv("conjunto_de_treinamento.csv")
test = pd.read_csv("conjunto_de_teste.csv")

ID_COL = "id_solicitante"
TARGET = "inadimplente"

y = train[TARGET].values
df = pd.concat([train.drop(columns=[TARGET]), test], axis=0, ignore_index=True)

# 1. Limpeza
cols_drop = ["grau_instrucao", "possui_telefone_celular", "qtde_contas_bancarias_especiais"]
df.drop(columns=[c for c in cols_drop if c in df.columns], inplace=True)

for c in df.select_dtypes(include=["object"]).columns:
    df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan, "XX": np.nan})

df["sexo"] = df["sexo"].fillna("N")
for c in ["possui_telefone_residencial", "vinculo_formal_com_empresa", "possui_telefone_trabalho"]:
    df[c] = (df[c] == "Y").astype(int)

df["local_onde_reside"] = pd.to_numeric(df["local_onde_reside"], errors="coerce").fillna(-1).astype(int)
df["local_onde_trabalha"] = pd.to_numeric(df["local_onde_trabalha"], errors="coerce").fillna(-1).astype(int)
df["cep_reside_1dig"] = (df["local_onde_reside"] // 100).astype(int)
df["cep_reside_2dig"] = (df["local_onde_reside"] // 10).astype(int)

# 2. Engenharia de Atributos focada nos padrões descobertos no Top 25
df["renda_mensal_regular"] = df["renda_mensal_regular"].clip(lower=0)
df["renda_extra"] = df["renda_extra"].clip(lower=0)
df["valor_patrimonio_pessoal"] = df["valor_patrimonio_pessoal"].clip(lower=0)

df["renda_tem_centavos"] = ((df["renda_mensal_regular"] % 1) > 0).astype(int)
df["renda_multiplo_100"] = ((df["renda_mensal_regular"] % 100) == 0).astype(int)
df["renda_multiplo_50"] = ((df["renda_mensal_regular"] % 50) == 0).astype(int)

df["renda_total"] = df["renda_mensal_regular"] + df["renda_extra"]
df["tem_renda_extra"] = (df["renda_extra"] > 0).astype(int)
df["razao_renda_extra"] = df["renda_extra"] / (df["renda_total"] + 1.0)
df["renda_per_capita"] = df["renda_total"] / (df["qtde_dependentes"] + 1.0)
df["tem_patrimonio"] = (df["valor_patrimonio_pessoal"] > 0).astype(int)
df["razao_patrimonio_renda"] = df["valor_patrimonio_pessoal"] / (df["renda_total"] * 12.0 + 1.0)

for c in ["renda_mensal_regular", "renda_total", "renda_per_capita", "valor_patrimonio_pessoal"]:
    df[f"log_{c}"] = np.log1p(df[c])

cartao_cols = [
    "possui_cartao_visa", "possui_cartao_mastercard",
    "possui_cartao_diners", "possui_cartao_amex", "possui_outros_cartoes"
]
df["total_cartoes"] = df[cartao_cols].sum(axis=1)
df["tem_algum_cartao"] = (df["total_cartoes"] > 0).astype(int)
df["indice_bancarizacao"] = df["total_cartoes"] + df["qtde_contas_bancarias"] + df["possui_carro"] + df["tem_patrimonio"]

df["idade_inicio_residencia"] = (df["idade"] - (df["meses_na_residencia"] / 12.0)).clip(lower=0)
df["razao_tempo_resid_idade"] = (df["meses_na_residencia"] / 12.0) / (df["idade"] + 1.0)
df["tem_meses_trabalho"] = (df["meses_no_trabalho"] > 0).astype(int)
df["tem_companheiro_info"] = (~df["profissao_companheiro"].isnull() | ~df["grau_instrucao_companheiro"].isnull()).astype(int)

df["nasceu_onde_reside"] = (df["estado_onde_nasceu"] == df["estado_onde_reside"]).astype(int)
df["trabalha_onde_reside_uf"] = (df["estado_onde_trabalha"] == df["estado_onde_reside"]).astype(int)
df["trabalha_onde_reside_cep"] = (
    (df["local_onde_trabalha"] == df["local_onde_reside"]) & (df["local_onde_reside"] > 0)
).astype(int)
df["informou_estado_trabalho"] = (~df["estado_onde_trabalha"].isnull()).astype(int)
df["informou_profissao"] = (~df["profissao"].isnull()).astype(int)
df["total_nulos_linha"] = df.isnull().sum(axis=1)
df["mesma_area_tel"] = (
    (df["codigo_area_telefone_residencial"] == df["codigo_area_telefone_trabalho"]) &
    (~df["codigo_area_telefone_residencial"].isnull())
).astype(int)

df["faixa_idade"] = pd.cut(
    df["idade"], bins=[0, 24, 32, 42, 55, 120],
    labels=["18-24", "25-32", "33-42", "43-55", "56+"]
).astype(str)
df["faixa_renda"] = pd.qcut(df["renda_total"], q=6, labels=False, duplicates="drop").astype(str)

# Agregações regionais e demográficas (as mais fortes do Top 25!)
for grp in ["local_onde_reside", "codigo_area_telefone_residencial", "estado_onde_reside", "produto_solicitado", "ocupacao"]:
    df[f"renda_pct_in_{grp}"] = df.groupby(grp)["renda_total"].rank(pct=True)
    df[f"idade_diff_{grp}"] = df["idade"] - df.groupby(grp)["idade"].transform("mean")
    df[f"cartoes_mean_{grp}"] = df.groupby(grp)["total_cartoes"].transform("mean")
    df[f"bancariz_mean_{grp}"] = df.groupby(grp)["indice_bancarizacao"].transform("mean")

# 3. Categóricas e Interações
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
    "envio_venc": ["forma_envio_solicitacao", "dia_vencimento"],
}

inter_cols = []
for name, cols in interactions.items():
    df[name] = df[cols[0]].fillna("MISSING").astype(str)
    for col in cols[1:]:
        df[name] = df[name] + "_" + df[col].fillna("MISSING").astype(str)
    inter_cols.append(name)

all_cat_cols = base_cat_cols + inter_cols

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

# 4. 5-Fold CV Rápido com CatBoost + LightGBM + XGBoost
N_SPLITS = 5
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

oof_cb = np.zeros(len(X))
oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))

test_cb = np.zeros(len(X_test))
test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))

global_mean = y.mean()

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    X_tr_num = X_enc.iloc[tr_idx].copy().reset_index(drop=True)
    X_va_num = X_enc.iloc[va_idx].copy().reset_index(drop=True)
    X_te_num = X_test_enc.copy().reset_index(drop=True)

    X_tr_cat = X.iloc[tr_idx].copy().reset_index(drop=True)
    X_va_cat = X.iloc[va_idx].copy().reset_index(drop=True)
    X_te_cat = X_test.copy().reset_index(drop=True)

    y_tr, y_va = y[tr_idx], y[va_idx]

    # Nested 4-Fold Target Encoding
    inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=200 + fold)
    for col in all_cat_cols:
        oof_te = np.full(len(X_tr_cat), global_mean)
        for in_tr, in_va in inner_skf.split(X_tr_cat, y_tr):
            st = pd.DataFrame({"k": X_tr_cat[col].iloc[in_tr], "y": y_tr[in_tr]}).groupby("k")["y"].agg(["count", "mean"])
            sm = (st["count"] * st["mean"] + 30.0 * global_mean) / (st["count"] + 30.0)
            oof_te[in_va] = X_tr_cat[col].iloc[in_va].map(sm).fillna(global_mean).values
        X_tr_num[f"{col}_te"] = oof_te

        st_f = pd.DataFrame({"k": X_tr_cat[col], "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
        sm_f = (st_f["count"] * st_f["mean"] + 30.0 * global_mean) / (st_f["count"] + 30.0)
        X_va_num[f"{col}_te"] = X_va_cat[col].map(sm_f).fillna(global_mean).values
        X_te_num[f"{col}_te"] = X_te_cat[col].map(sm_f).fillna(global_mean).values

    # CatBoost
    cb = CatBoostClassifier(
        iterations=1800, learning_rate=0.03, depth=6, l2_leaf_reg=12.0,
        random_strength=1.5, subsample=0.8, max_ctr_complexity=2, one_hot_max_size=10,
        eval_metric="Logloss", random_seed=42 + fold, thread_count=-1, verbose=False
    )
    cb.fit(X_tr_cat, y_tr, cat_features=all_cat_cols, eval_set=(X_va_cat, y_va), early_stopping_rounds=80, verbose=False)
    oof_cb[va_idx] = cb.predict_proba(X_va_cat)[:, 1]
    test_cb += cb.predict_proba(X_te_cat)[:, 1] / N_SPLITS

    # LightGBM
    model_lgb = lgb.LGBMClassifier(
        n_estimators=1500, learning_rate=0.015, num_leaves=23, max_depth=5,
        min_child_samples=60, subsample=0.75, subsample_freq=1, colsample_bytree=0.55,
        reg_alpha=5.0, reg_lambda=12.0, random_state=42 + fold, n_jobs=-1, verbose=-1
    )
    model_lgb.fit(X_tr_num, y_tr, eval_set=[(X_va_num, y_va)], callbacks=[lgb.early_stopping(70, verbose=False)])
    oof_lgb[va_idx] = model_lgb.predict_proba(X_va_num)[:, 1]
    test_lgb += model_lgb.predict_proba(X_te_num)[:, 1] / N_SPLITS

    # XGBoost
    model_xgb = xgb.XGBClassifier(
        n_estimators=1500, learning_rate=0.015, max_depth=4, min_child_weight=45,
        subsample=0.75, colsample_bytree=0.55, reg_alpha=5.0, reg_lambda=12.0,
        tree_method="hist", eval_metric="logloss", early_stopping_rounds=70,
        random_state=42 + fold, n_jobs=-1
    )
    model_xgb.fit(X_tr_num, y_tr, eval_set=[(X_va_num, y_va)], verbose=False)
    oof_xgb[va_idx] = model_xgb.predict_proba(X_va_num)[:, 1]
    test_xgb += model_xgb.predict_proba(X_te_num)[:, 1] / N_SPLITS

print(f"Tempo total: {time.time() - t0:.1f}s")
print(f"CatBoost -> Acurácia: {accuracy_score(y, (oof_cb >= 0.5).astype(int)):.5f} | AUC: {roc_auc_score(y, oof_cb):.5f}")
print(f"LightGBM -> Acurácia: {accuracy_score(y, (oof_lgb >= 0.5).astype(int)):.5f} | AUC: {roc_auc_score(y, oof_lgb):.5f}")
print(f"XGBoost  -> Acurácia: {accuracy_score(y, (oof_xgb >= 0.5).astype(int)):.5f} | AUC: {roc_auc_score(y, oof_xgb):.5f}")

oof_ens = 0.50 * oof_cb + 0.25 * oof_lgb + 0.25 * oof_xgb
test_ens = 0.50 * test_cb + 0.25 * test_lgb + 0.25 * test_xgb
print(f"\n>>> ENSEMBLE V4 -> Acurácia: {accuracy_score(y, (oof_ens >= 0.5).astype(int)):.5f} | AUC: {roc_auc_score(y, oof_ens):.5f}")

pd.DataFrame({ID_COL: test[ID_COL], TARGET: (test_ens >= 0.50).astype(int)}).to_csv("submissao_ensemble_v4.csv", index=False)
print("Arquivo 'submissao_ensemble_v4.csv' salvo com sucesso!")