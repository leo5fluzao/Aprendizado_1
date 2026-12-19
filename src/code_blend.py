import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OrdinalEncoder
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

# ==========================================
# 1. CARREGAMENTO E LIMPEZA INICIAL
# ==========================================
train = pd.read_csv("conjunto_de_treinamento.csv")
test = pd.read_csv("conjunto_de_teste.csv")
sample_sub = pd.read_csv("exemplo_arquivo_respostas.csv")

ID_COL = "id_solicitante"
TARGET = "inadimplente"

y = train[TARGET].values
df = pd.concat([train.drop(columns=[TARGET]), test], axis=0, ignore_index=True)

# Remove colunas sabidamente quebradas/duplicadas conforme dicionário e diagnóstico
cols_drop = [
    "grau_instrucao",                   # constante = 0
    "possui_telefone_celular",          # constante = 'N'
    "qtde_contas_bancarias_especiais"   # idêntica a qtde_contas_bancarias
]
df.drop(columns=cols_drop, inplace=True)

# Limpa strings vazias (' ' ou '') substituindo por NaN
obj_cols = df.select_dtypes(include=["object"]).columns
for c in obj_cols:
    df[c] = df[c].astype(str).str.strip()
    df[c] = df[c].replace({"": np.nan, "nan": np.nan, "None": np.nan, "XX": np.nan})

# Tratamento específico indicado no dicionário
df["sexo"] = df["sexo"].fillna("N")

# Converte Y/N para 1/0
yn_cols = ["possui_telefone_residencial", "vinculo_formal_com_empresa", "possui_telefone_trabalho"]
for c in yn_cols:
    df[c] = (df[c] == "Y").astype(int)

# Garante que códigos de área e CEP sejam tratados de forma limpa
df["local_onde_reside"] = df["local_onde_reside"].fillna(-1).astype(int)
df["local_onde_trabalha"] = df["local_onde_trabalha"].fillna(-1).astype(int)
df["cep_reside_1dig"] = (df["local_onde_reside"] // 100).astype(int)  # Região postal (0 a 9)
df["cep_reside_2dig"] = (df["local_onde_reside"] // 10).astype(int)   # Sub-região postal

# ==========================================
# 2. ENGENHARIA DE ATRIBUTOS (FEATURE ENGINEERING)
# ==========================================
# 2.1 Renda e Patrimônio
df["renda_mensal_regular"] = df["renda_mensal_regular"].clip(lower=0)
df["renda_extra"] = df["renda_extra"].clip(lower=0)
df["valor_patrimonio_pessoal"] = df["valor_patrimonio_pessoal"].clip(lower=0)

df["renda_total"] = df["renda_mensal_regular"] + df["renda_extra"]
df["tem_renda_extra"] = (df["renda_extra"] > 0).astype(int)
df["razao_renda_extra"] = df["renda_extra"] / (df["renda_total"] + 1.0)
df["renda_per_capita"] = df["renda_total"] / (df["qtde_dependentes"] + 1.0)
df["renda_regular_per_capita"] = df["renda_mensal_regular"] / (df["qtde_dependentes"] + 1.0)

df["tem_patrimonio"] = (df["valor_patrimonio_pessoal"] > 0).astype(int)
df["razao_patrimonio_renda"] = df["valor_patrimonio_pessoal"] / (df["renda_total"] * 12.0 + 1.0)

# Transformações logarítmicas para reduzir impacto de outliers
for c in ["renda_mensal_regular", "renda_extra", "renda_total", "renda_per_capita", "valor_patrimonio_pessoal"]:
    df[f"log_{c}"] = np.log1p(df[c])

# 2.2 Bancarização e Cartões de Crédito
cartao_cols = [
    "possui_cartao_visa", "possui_cartao_mastercard",
    "possui_cartao_diners", "possui_cartao_amex", "possui_outros_cartoes"
]
df["total_cartoes"] = df[cartao_cols].sum(axis=1)
df["tem_algum_cartao"] = (df["total_cartoes"] > 0).astype(int)
df["tem_cartao_premium"] = ((df["possui_cartao_diners"] == 1) | (df["possui_cartao_amex"] == 1)).astype(int)
df["indice_bancarizacao"] = df["total_cartoes"] + df["qtde_contas_bancarias"] + df["possui_carro"] + df["tem_patrimonio"]

# 2.3 Estabilidade, Idade e Perfil Familiar
df["idade_inicio_residencia"] = (df["idade"] - (df["meses_na_residencia"] / 12.0)).clip(lower=0)
df["razao_tempo_resid_idade"] = (df["meses_na_residencia"] / 12.0) / (df["idade"] + 1.0)
df["tem_meses_trabalho"] = (df["meses_no_trabalho"] > 0).astype(int)
df["tem_companheiro_info"] = (~df["profissao_companheiro"].isnull() | ~df["grau_instrucao_companheiro"].isnull()).astype(int)
df["tem_dependentes"] = (df["qtde_dependentes"] > 0).astype(int)

# 2.4 Consistência Geográfica e Completude Cadastral
df["nasceu_onde_reside"] = (df["estado_onde_nasceu"] == df["estado_onde_reside"]).astype(int)
df["trabalha_onde_reside_uf"] = (df["estado_onde_trabalha"] == df["estado_onde_reside"]).astype(int)
df["trabalha_onde_reside_cep"] = (
    (df["local_onde_trabalha"] == df["local_onde_reside"]) & (df["local_onde_reside"] > 0)
).astype(int)
df["informou_estado_trabalho"] = (~df["estado_onde_trabalha"].isnull()).astype(int)
df["informou_profissao"] = (~df["profissao"].isnull()).astype(int)
df["total_nulos_linha"] = df.isnull().sum(axis=1)

# 2.5 Agregações por grupo (Renda relativa ao perfil do solicitante)
for grp in ["estado_onde_reside", "produto_solicitado", "ocupacao", "idade"]:
    grp_mean = df.groupby(grp)["renda_total"].transform("mean")
    grp_med = df.groupby(grp)["renda_total"].transform("median")
    df[f"renda_diff_mean_{grp}"] = df["renda_total"] - grp_mean
    df[f"renda_ratio_med_{grp}"] = df["renda_total"] / (grp_med + 1.0)

# ==========================================
# 3. PREPARAÇÃO DE CATEGÓRICAS E FREQUENCY ENCODING
# ==========================================
cat_cols = [
    "produto_solicitado", "dia_vencimento", "forma_envio_solicitacao",
    "tipo_endereco", "sexo", "estado_civil", "nacionalidade",
    "estado_onde_nasceu", "estado_onde_reside", "codigo_area_telefone_residencial",
    "tipo_residencia", "estado_onde_trabalha", "codigo_area_telefone_trabalho",
    "profissao", "ocupacao", "profissao_companheiro", "grau_instrucao_companheiro",
    "local_onde_reside", "local_onde_trabalha", "cep_reside_1dig", "cep_reside_2dig"
]

# Interações categóricas importantes
df["prod_x_envio"] = df["produto_solicitado"].astype(str) + "_" + df["forma_envio_solicitacao"].astype(str)
df["prod_x_venc"] = df["produto_solicitado"].astype(str) + "_" + df["dia_vencimento"].astype(str)
df["uf_x_prod"] = df["estado_onde_reside"].astype(str) + "_" + df["produto_solicitado"].astype(str)
cat_cols += ["prod_x_envio", "prod_x_venc", "uf_x_prod"]

for c in cat_cols:
    df[c] = df[c].fillna("MISSING").astype(str)
    # Frequency Encoding (calculado sobre treino+teste, pois não usa o target)
    freq = df[c].value_counts()
    df[f"{c}_freq"] = df[c].map(freq).astype(int)

# Separa novamente treino e teste
X = df.iloc[:len(train)].drop(columns=[ID_COL]).copy()
X_test = df.iloc[len(train):].drop(columns=[ID_COL]).copy()

# Codificação ordinal para LightGBM e XGBoost
X_enc = X.copy()
X_test_enc = X_test.copy()
oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_enc[cat_cols] = oe.fit_transform(X_enc[cat_cols])
X_test_enc[cat_cols] = oe.transform(X_test_enc[cat_cols])

# ==========================================
# 4. VALIDAÇÃO CRUZADA (10-FOLD) + OUT-OF-FOLD TARGET ENCODING + ENSEMBLE
# ==========================================
N_SPLITS = 10
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
oof_cat = np.zeros(len(X))

test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))
test_cat = np.zeros(len(X_test))

te_cols = [
    "local_onde_reside", "cep_reside_2dig", "codigo_area_telefone_residencial",
    "profissao", "ocupacao", "estado_onde_reside", "estado_civil",
    "prod_x_envio", "prod_x_venc", "uf_x_prod"
]

global_mean = y.mean()

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    # Cópias por fold para adicionar Target Encoding sem vazamento
    X_tr_num, X_va_num, X_te_num = X_enc.iloc[tr_idx].copy(), X_enc.iloc[va_idx].copy(), X_test_enc.copy()
    X_tr_cat, X_va_cat, X_te_cat = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy(), X_test.copy()
    y_tr, y_va = y[tr_idx], y[va_idx]

    # Out-of-Fold Smoothed Target Encoding
    for col in te_cols:
        stats = pd.DataFrame({"key": X[col].iloc[tr_idx], "y": y_tr}).groupby("key")["y"].agg(["count", "mean"])
        smooth = (stats["count"] * stats["mean"] + 20.0 * global_mean) / (stats["count"] + 20.0)
        for df_target, src_series in [(X_tr_num, X[col].iloc[tr_idx]), (X_va_num, X[col].iloc[va_idx]), (X_te_num, X_test[col])]:
            df_target[f"{col}_te"] = src_series.map(smooth).fillna(global_mean).values

    # --- Modelo 1: LightGBM ---
    model_lgb = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.02,
        num_leaves=31,
        max_depth=6,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=5.0,
        random_state=42 + fold,
        n_jobs=-1,
        verbose=-1
    )
    model_lgb.fit(
        X_tr_num, y_tr,
        eval_set=[(X_va_num, y_va)],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(80, verbose=False)]
    )
    oof_lgb[va_idx] = model_lgb.predict_proba(X_va_num)[:, 1]
    test_lgb += model_lgb.predict_proba(X_te_num)[:, 1] / N_SPLITS

    # --- Modelo 2: CatBoost (excelente para categóricas nativas) ---
    model_cat = CatBoostClassifier(
        iterations=2500,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=8.0,
        eval_metric="Logloss",
        random_seed=42 + fold,
        verbose=False
    )
    model_cat.fit(
        X_tr_cat, y_tr,
        cat_features=cat_cols,
        eval_set=(X_va_cat, y_va),
        early_stopping_rounds=100,
        verbose=False
    )
    oof_cat[va_idx] = model_cat.predict_proba(X_va_cat)[:, 1]
    test_cat += model_cat.predict_proba(X_te_cat)[:, 1] / N_SPLITS

    # --- Modelo 3: XGBoost ---
    model_xgb = xgb.XGBClassifier(
        n_estimators=2000,
        learning_rate=0.02,
        max_depth=5,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=5.0,
        eval_metric="logloss",
        early_stopping_rounds=80,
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

    print(f"Fold {fold+1:02d}/{N_SPLITS} concluído.")

# ==========================================
# 5. AVALIAÇÃO INDIVIDUAL, ENSEMBLE E SUBMISSÃO
# ==========================================
print("\n=== RESULTADOS OUT-OF-FOLD (CV 10-FOLDS, THRESHOLD 0.50) ===")
for name, oof in [("LightGBM", oof_lgb), ("CatBoost", oof_cat), ("XGBoost ", oof_xgb)]:
    acc = accuracy_score(y, (oof >= 0.50).astype(int))
    auc = roc_auc_score(y, oof)
    print(f"{name} -> Acurácia: {acc:.5f} ({acc*100:.2f}%) | ROC-AUC: {auc:.5f}")

# Blend ponderado (CatBoost costuma ir muito bem aqui pelas categóricas nativas)
oof_blend = 0.35 * oof_lgb + 0.40 * oof_cat + 0.25 * oof_xgb
test_blend = 0.35 * test_lgb + 0.40 * test_cat + 0.25 * test_xgb

acc_blend_50 = accuracy_score(y, (oof_blend >= 0.50).astype(int))
auc_blend = roc_auc_score(y, oof_blend)
print(f"\n>>> ENSEMBLE (Threshold 0.50) -> Acurácia: {acc_blend_50:.5f} ({acc_blend_50*100:.2f}%) | ROC-AUC: {auc_blend:.5f}")

# Verifica se um pequeno ajuste fino no threshold melhora o CV (com cuidado contra overfitting)
best_th = 0.50
best_acc = acc_blend_50
for th in np.arange(0.47, 0.531, 0.005):
    acc_th = accuracy_score(y, (oof_blend >= th).astype(int))
    if acc_th > best_acc:
        best_acc = acc_th
        best_th = th

print(f">>> ENSEMBLE (Threshold {best_th:.3f}) -> Acurácia: {best_acc:.5f} ({best_acc*100:.2f}%)")

# Salva duas submissões para você testar no Kaggle
sub_50 = pd.DataFrame({ID_COL: test[ID_COL], TARGET: (test_blend >= 0.50).astype(int)})
sub_50.to_csv("submissao_ensemble_th50.csv", index=False)

sub_opt = pd.DataFrame({ID_COL: test[ID_COL], TARGET: (test_blend >= best_th).astype(int)})
sub_opt.to_csv("submissao_ensemble_th_opt.csv", index=False)

print("\nArquivos 'submissao_ensemble_th50.csv' e 'submissao_ensemble_th_opt.csv' gerados!")
print("Proporção de classes previstas (th=0.50):")
print(sub_50[TARGET].value_counts(normalize=True).round(4))