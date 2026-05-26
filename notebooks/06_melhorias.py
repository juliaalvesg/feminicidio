"""
06_melhorias.py
Melhorias do Modelo — Engenharia de Atributos + Taxa por UF + Random Forest
Projeto: Fatores de risco para feminicídio no Brasil
Disciplina: Ciência de Dados — Dom Helder Centro Universitário

O que este arquivo faz:
  1. Cria features novas (índices compostos de violência)
  2. Adiciona taxa de feminicídio por UF como contexto territorial
  3. Retreina Árvore de Decisão com as features melhoradas
  4. Testa Random Forest como modelo adicional
  5. Compara tudo com os resultados anteriores
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    ConfusionMatrixDisplay, RocCurveDisplay
)
from imblearn.over_sampling import SMOTE

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.titlesize": 13})
FIGDIR = "outputs/figures"
METDIR = "outputs/metrics"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(METDIR, exist_ok=True)

print("=" * 60)
print("FASE 6 — MELHORIAS DO MODELO")
print("=" * 60)

# ════════════════════════════════════════════════════════════
# 1. CARREGAR BASE BRUTA E REPROCESSAR COM MELHORIAS
# ════════════════════════════════════════════════════════════
print("\n[1/9] Carregando base bruta PNS 2019...")
df = pd.read_csv("data/raw/pns_violencia_fem_2019.csv", encoding="utf-8")
print(f"  Shape original: {df.shape}")

# ════════════════════════════════════════════════════════════
# 2. CONSTRUIR VARIÁVEL ALVO (mesma do 02_limpeza.py)
# ════════════════════════════════════════════════════════════
print("\n[2/9] Construindo variável alvo composta...")

INDICADORES_RISCO_LETAL = {
    "Agressão física com arma (faca, arma de fogo)": "Sim",
    "Agressão física: estrangular/asfixiar/queimar": "Sim",
    "Ameaça contra pessoa importante (12 meses)": "Sim",
    "Violência sexual na vida: ameaça/forçar ato sexual": "Sim",
}

condicao = pd.Series(False, index=df.index)
for col, val in INDICADORES_RISCO_LETAL.items():
    condicao = condicao | (df[col] == val)

TARGET = "RISCO_FEMINICIDIO"
df[TARGET] = condicao.astype(int)

print(f"  Alto risco:  {df[TARGET].sum():,} ({df[TARGET].mean()*100:.1f}%)")
print(f"  Baixo risco: {(df[TARGET]==0).sum():,} ({(1-df[TARGET].mean())*100:.1f}%)")

# ════════════════════════════════════════════════════════════
# 3. MELHORIA A — TAXA DE FEMINICÍDIO POR UF
#    Adiciona contexto territorial real baseado na série histórica
# ════════════════════════════════════════════════════════════
print("\n[3/9] Melhoria A — Taxa de feminicídio por UF...")

df_hist = pd.read_csv("data/raw/feminicidio_serie_historica.csv",
                      encoding="utf-8", low_memory=False)
df_geo  = pd.read_csv("data/raw/geo_macroregiao.csv", encoding="utf-8")

# Calcular taxa por UF (por 100k habitantes)
df_geo_uf = df_geo[["MUNCOD", "sg_uf", "uf", "populacao_ibge_2022"]].rename(
    columns={"MUNCOD": "COD_MUNICIPIO_OBITO"}
)
df_merge = df_hist[df_hist["TIPO_OBITO"] == "HOMICIDIO"].merge(
    df_geo_uf, on="COD_MUNICIPIO_OBITO", how="left"
)
pop_uf   = df_geo.groupby("uf")["populacao_ibge_2022"].sum()
casos_uf = df_merge.groupby("uf").size()
taxa_uf  = (casos_uf / pop_uf * 100000).round(2).reset_index()
taxa_uf.columns = ["Unidade da Federação", "taxa_feminicidio_uf"]

# Join com PNS 2019
df = df.merge(taxa_uf, on="Unidade da Federação", how="left")
df["taxa_feminicidio_uf"] = df["taxa_feminicidio_uf"].fillna(df["taxa_feminicidio_uf"].median())
print(f"  Taxa adicionada — min: {df['taxa_feminicidio_uf'].min():.1f} | "
      f"max: {df['taxa_feminicidio_uf'].max():.1f} por 100k hab")

# ════════════════════════════════════════════════════════════
# 4. MELHORIA B — ENGENHARIA DE ATRIBUTOS (ÍNDICES COMPOSTOS)
#    Captura padrões de escalada que colunas isoladas não capturam
# ════════════════════════════════════════════════════════════
print("\n[4/9] Melhoria B — Engenharia de atributos...")

# ── Índice de violência física acumulada (0 a 3) ─────────────
# Soma quantos tipos diferentes de agressão física sofreu
df["indice_violencia_fisica"] = (
    (df["Agressão física: tapa/bofetada"] == "Sim").astype(int) +
    (df["Agressão física: empurrão/segurar/jogar objeto"] == "Sim").astype(int) +
    (df["Agressão física: soco/chute/puxão de cabelo"] == "Sim").astype(int)
)

# ── Índice de violência sexual acumulada (0 a 2) ─────────────
# Combina violência sexual recente e histórica
df["indice_violencia_sexual"] = (
    (df["Violência sexual (12 meses): toque/beijo/manipulação"] == "Sim").astype(int) +
    (df["Violência sexual (12 meses): ameaça/forçar ato sexual"] == "Sim").astype(int)
)

# ── Índice de controle coercitivo (0 a 4) ───────────────────
# Comportamentos que indicam dominação e controle pelo agressor
df["indice_controle_coercitivo"] = (
    (df["Gritos/xingamentos (12 meses)"] == "Sim").astype(int) +
    (df["Ofensa/humilhação em público (12 meses)"] == "Sim").astype(int) +
    (df["Destruiu algo seu (12 meses)"] == "Sim").astype(int) +
    (df["Ameaças/redes sociais (12 meses)"] == "Sim").astype(int)
)

# ── Flag: agressor é parceiro íntimo ────────────────────────
# Parceiro íntimo (atual ou ex) é o perfil de maior risco letal
parceiros = ["Cônjuge/companheiro(a)", "Ex-cônjuge/companheiro(a)",
             "Namorado(a)/ex"]
df["agressor_parceiro_intimo"] = (
    df["Autor da violência psicológica"].isin(parceiros)
).astype(int)

# ── Flag: violência no domicílio ────────────────────────────
# Violência doméstica tem maior risco de escalada letal
df["violencia_em_casa"] = (
    df["Local da violência psicológica"] == "Residência"
).astype(int)

# ── Índice de escalada total (0 a 9) ────────────────────────
# Combinação de todos os índices — captura gravidade global
df["indice_escalada_total"] = (
    df["indice_violencia_fisica"] +
    df["indice_violencia_sexual"] +
    df["indice_controle_coercitivo"] +
    df["agressor_parceiro_intimo"] +
    df["violencia_em_casa"]
)

novas_features = [
    "indice_violencia_fisica",
    "indice_violencia_sexual",
    "indice_controle_coercitivo",
    "agressor_parceiro_intimo",
    "violencia_em_casa",
    "indice_escalada_total",
    "taxa_feminicidio_uf",
]
print(f"  {len(novas_features)} features novas criadas:")
for f in novas_features:
    print(f"    + {f}")

# ════════════════════════════════════════════════════════════
# 5. PRÉ-PROCESSAMENTO (igual ao 02_limpeza.py + novas features)
# ════════════════════════════════════════════════════════════
print("\n[5/9] Pré-processamento...")

# Remover colunas definidas pela equipe
COLUNAS_REMOVER = [
    "Frequência da violência sexual",
    "DST ou gravidez por ato sexual forçado",
    "Internação por 24h ou mais",
    "Local da violência sexual",
    "Recebeu atendimento de saúde",
    "Local do atendimento de saúde",
]
df = df.drop(columns=[c for c in COLUNAS_REMOVER if c in df.columns])

# Remover colunas que compõem o target (anti-leakage)
df = df.drop(columns=list(INDICADORES_RISCO_LETAL.keys()))

# Tratar "Não aplicável"
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].replace("Não aplicável", "Não")

# Separar X e y
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Encoding One-Hot nas categóricas
cat_cols = X.select_dtypes(include="object").columns.tolist()
X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=False, dtype=int)

# Normalizar todas as colunas numéricas (agora tem mais)
num_cols = X_encoded.select_dtypes(include=["float64", "int64"]).columns.tolist()
scaler = MinMaxScaler()
X_encoded[num_cols] = scaler.fit_transform(X_encoded[num_cols])

print(f"  Features originais:  129")
print(f"  Features melhoradas: {X_encoded.shape[1]}")
print(f"  Features novas adicionadas: {X_encoded.shape[1] - 129}")

# SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_encoded, y)

# Divisão treino/teste (mesma seed — comparação justa)
X_train, _, y_train, _ = train_test_split(
    X_res, y_res, test_size=0.3, random_state=42, stratify=y_res
)
X_test = X_encoded  # teste sempre na base real
y_test = y

print(f"  Treino (SMOTE): {X_train.shape[0]:,} | Teste real: {X_test.shape[0]:,}")

# ════════════════════════════════════════════════════════════
# 6. MODELO 1 — ÁRVORE DE DECISÃO MELHORADA
# ════════════════════════════════════════════════════════════
print("\n[6/9] Árvore de Decisão com features melhoradas...")

cv_strat = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

param_grid = {
    "max_depth": [3, 4, 5, 6, 7],
    "min_samples_leaf": [5, 10, 20, 30],
    "criterion": ["gini", "entropy"],
}
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid, cv=cv_strat, scoring="f1", n_jobs=-1
)
grid.fit(X_train, y_train)
best_dt = grid.best_estimator_

y_pred_dt  = best_dt.predict(X_test)
y_prob_dt  = best_dt.predict_proba(X_test)[:, 1]
cv_dt      = cross_val_score(best_dt, X_test, y_test, cv=cv_strat, scoring="accuracy")

met_dt_novo = {
    "modelo":    f"Árvore Melhorada (depth={grid.best_params_['max_depth']})",
    "acuracia":  accuracy_score(y_test, y_pred_dt),
    "precisao":  precision_score(y_test, y_pred_dt),
    "recall":    recall_score(y_test, y_pred_dt),
    "f1":        f1_score(y_test, y_pred_dt),
    "roc_auc":   roc_auc_score(y_test, y_prob_dt),
    "cv_media":  cv_dt.mean(),
    "cv_std":    cv_dt.std(),
}
print(f"  Parâmetros: {grid.best_params_}")
print(f"  Acurácia:  {met_dt_novo['acuracia']:.4f}")
print(f"  F1-Score:  {met_dt_novo['f1']:.4f}")
print(f"  ROC-AUC:   {met_dt_novo['roc_auc']:.4f}")
print(f"  CV:        {met_dt_novo['cv_media']:.4f} ± {met_dt_novo['cv_std']:.4f}")

# ════════════════════════════════════════════════════════════
# 7. MODELO 2 — RANDOM FOREST
# ════════════════════════════════════════════════════════════
print("\n[7/9] Random Forest...")

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]
cv_rf     = cross_val_score(rf, X_test, y_test, cv=cv_strat, scoring="accuracy")

met_rf = {
    "modelo":   "Random Forest (200 árvores)",
    "acuracia": accuracy_score(y_test, y_pred_rf),
    "precisao": precision_score(y_test, y_pred_rf),
    "recall":   recall_score(y_test, y_pred_rf),
    "f1":       f1_score(y_test, y_pred_rf),
    "roc_auc":  roc_auc_score(y_test, y_prob_rf),
    "cv_media": cv_rf.mean(),
    "cv_std":   cv_rf.std(),
}
print(f"  Acurácia:  {met_rf['acuracia']:.4f}")
print(f"  F1-Score:  {met_rf['f1']:.4f}")
print(f"  ROC-AUC:   {met_rf['roc_auc']:.4f}")
print(f"  CV:        {met_rf['cv_media']:.4f} ± {met_rf['cv_std']:.4f}")

# ════════════════════════════════════════════════════════════
# 8. COMPARAÇÃO COMPLETA — ANTES E DEPOIS
# ════════════════════════════════════════════════════════════
print("\n[8/9] Gerando comparação e gráficos...")

# Resultados anteriores (do 03 e 04)
resultados_anteriores = {
    "Árvore Original":   {"acuracia": 0.7460, "precisao": 0.7197, "recall": 0.6420,
                          "f1": 0.6786, "roc_auc": 0.8046, "cv_media": 0.7364, "cv_std": 0.0148},
    "KNN Original":      {"acuracia": 0.8115, "precisao": 0.7389, "recall": 0.8485,
                          "f1": 0.7899, "roc_auc": 0.8876, "cv_media": 0.7105, "cv_std": 0.0119},
}

todos = {
    "Árvore Original":         resultados_anteriores["Árvore Original"],
    "KNN Original":            resultados_anteriores["KNN Original"],
    "Árvore Melhorada":        met_dt_novo,
    "Random Forest":           met_rf,
}

df_comp = pd.DataFrame(todos).T[["acuracia","precisao","recall","f1","roc_auc","cv_media","cv_std"]]
df_comp.to_csv(f"{METDIR}/comparacao_melhorias.csv")

print("\n  ── TABELA COMPARATIVA COMPLETA ──")
print(f"  {'Modelo':<25} {'Acurácia':>9} {'Precisão':>9} {'Recall':>9} "
      f"{'F1':>9} {'ROC-AUC':>9} {'CV':>9}")
print("  " + "-"*75)
for nome, m in todos.items():
    print(f"  {nome:<25} {m['acuracia']:>9.4f} {m['precisao']:>9.4f} "
          f"{m['recall']:>9.4f} {m['f1']:>9.4f} {m['roc_auc']:>9.4f} "
          f"{m['cv_media']:>9.4f}")

# ── Gráfico A: Comparação de todas as métricas ──────────────
metricas_plot = ["acuracia", "f1", "roc_auc", "cv_media"]
labels_pt     = ["Acurácia", "F1-Score", "ROC-AUC", "CV 10-fold"]
cores         = ["#90CAF9", "#64B5F6", "#E53935", "#B71C1C"]
modelos       = list(todos.keys())

x     = np.arange(len(metricas_plot))
width = 0.2

fig, ax = plt.subplots(figsize=(14, 6))
for i, (nome, cor) in enumerate(zip(modelos, cores)):
    vals = [todos[nome][m] for m in metricas_plot]
    bars = ax.bar(x + i*width, vals, width, label=nome,
                  color=cor, alpha=0.9, edgecolor="white")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom',
                fontsize=7, fontweight='bold')

ax.set_title("Comparação de Métricas — Modelos Originais vs Melhorados")
ax.set_ylabel("Valor")
ax.set_xticks(x + width*1.5)
ax.set_xticklabels(labels_pt)
ax.set_ylim(0, 1.08)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/24_comparacao_melhorias.png")
plt.close()
print(f"  ✓ 24_comparacao_melhorias.png")

# ── Gráfico B: Curvas ROC — todos os modelos ────────────────
# Carregar modelos originais para plotar
with open("data/processed/modelo_arvore.pkl", "rb") as f:
    dt_orig = pickle.load(f)
with open("data/processed/modelo_knn.pkl", "rb") as f:
    knn_orig = pickle.load(f)

# Base original para os modelos originais
df_clean_orig = pd.read_csv("data/processed/pns_2019_clean.csv")
X_orig = df_clean_orig.drop(columns=["RISCO_FEMINICIDIO"])
y_orig = df_clean_orig["RISCO_FEMINICIDIO"]

fig, ax = plt.subplots(figsize=(8, 6))
RocCurveDisplay.from_predictions(y_orig, dt_orig.predict_proba(X_orig)[:,1],
    ax=ax, name=f"Árvore Original (AUC={0.8046:.3f})",
    color="#90CAF9", linestyle="--", linewidth=1.5)
RocCurveDisplay.from_predictions(y_orig, knn_orig.predict_proba(X_orig)[:,1],
    ax=ax, name=f"KNN Original (AUC={0.8876:.3f})",
    color="#64B5F6", linestyle="--", linewidth=1.5)
RocCurveDisplay.from_predictions(y_test, y_prob_dt,
    ax=ax, name=f"Árvore Melhorada (AUC={met_dt_novo['roc_auc']:.3f})",
    color="#E53935", linewidth=2)
RocCurveDisplay.from_predictions(y_test, y_prob_rf,
    ax=ax, name=f"Random Forest (AUC={met_rf['roc_auc']:.3f})",
    color="#B71C1C", linewidth=2)
ax.plot([0,1],[0,1],"k:", label="Aleatório")
ax.set_title("Curvas ROC — Todos os Modelos")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/25_roc_todos_modelos.png")
plt.close()
print(f"  ✓ 25_roc_todos_modelos.png")

# ── Gráfico C: Importância das features novas (Random Forest) 
importancias_rf = pd.Series(rf.feature_importances_, index=X_encoded.columns)

# Destacar as features novas criadas
top20_rf = importancias_rf.nlargest(20).sort_values()
cores_barras = [
    "#E53935" if any(f in idx for f in novas_features) else "#90CAF9"
    for idx in top20_rf.index
]

fig, ax = plt.subplots(figsize=(12, 8))
top20_rf.plot(kind="barh", ax=ax, color=cores_barras, edgecolor="white")
ax.set_title("Top 20 Fatores de Risco — Random Forest\n"
             "(vermelho = features novas de engenharia de atributos)")
ax.set_xlabel("Importância")
vermelho = mpatches.Patch(color="#E53935", label="Feature nova (engenharia)")
azul     = mpatches.Patch(color="#90CAF9", label="Feature original")
ax.legend(handles=[vermelho, azul], loc="lower right")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/26_importancia_rf.png")
plt.close()
print(f"  ✓ 26_importancia_rf.png")

# ── Gráfico D: Matriz de confusão — Random Forest ───────────
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred_rf, ax=ax,
    display_labels=["Baixo Risco", "Alto Risco"],
    colorbar=False, cmap="Reds"
)
ax.set_title("Matriz de Confusão — Random Forest")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/27_matriz_confusao_rf.png")
plt.close()
print(f"  ✓ 27_matriz_confusao_rf.png")

# ── Gráfico E: Ganho por métrica (antes vs depois) ──────────
metricas_ganho = ["acuracia", "f1", "roc_auc"]
labels_ganho   = ["Acurácia", "F1-Score", "ROC-AUC"]

ganho_dt = [met_dt_novo[m] - resultados_anteriores["Árvore Original"][m]
            for m in metricas_ganho]
ganho_rf = [met_rf[m] - resultados_anteriores["Árvore Original"][m]
            for m in metricas_ganho]

x = np.arange(len(metricas_ganho))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - width/2, ganho_dt, width, label="Árvore Melhorada vs Original",
            color="#E53935", alpha=0.85, edgecolor="white")
b2 = ax.bar(x + width/2, ganho_rf, width, label="Random Forest vs Árvore Original",
            color="#B71C1C", alpha=0.85, edgecolor="white")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Ganho das Melhorias em Relação à Árvore Original")
ax.set_ylabel("Ganho (pontos percentuais)")
ax.set_xticks(x)
ax.set_xticklabels(labels_ganho)
ax.legend()
for bar in list(b1) + list(b2):
    val = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2,
            val + 0.001 if val >= 0 else val - 0.006,
            f'{val:+.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{FIGDIR}/28_ganho_melhorias.png")
plt.close()
print(f"  ✓ 28_ganho_melhorias.png")

# ── Top 10 fatores — Random Forest (para o artigo) ──────────
top10_rf = importancias_rf.nlargest(10)
print(f"\n  ── Top 10 Fatores — Random Forest ──")
for i, (fator, imp) in enumerate(top10_rf.items(), 1):
    eh_nova = "★ NOVA" if any(f in fator for f in novas_features) else ""
    print(f"  {i:2d}. [{imp:.4f}] {fator[:60]} {eh_nova}")

# ════════════════════════════════════════════════════════════
# 9. RELATÓRIO FINAL DE MELHORIAS
# ════════════════════════════════════════════════════════════
print("\n[9/9] Relatório final...")

print("\n" + "=" * 60)
print("RESUMO DOS GANHOS")
print("=" * 60)

ref = resultados_anteriores["Árvore Original"]
for nome, m in [("Árvore Melhorada", met_dt_novo), ("Random Forest", met_rf)]:
    print(f"\n  {nome} vs Árvore Original:")
    print(f"    Acurácia:  {ref['acuracia']:.4f} → {m['acuracia']:.4f}  "
          f"({m['acuracia']-ref['acuracia']:+.4f})")
    print(f"    F1-Score:  {ref['f1']:.4f} → {m['f1']:.4f}  "
          f"({m['f1']-ref['f1']:+.4f})")
    print(f"    ROC-AUC:   {ref['roc_auc']:.4f} → {m['roc_auc']:.4f}  "
          f"({m['roc_auc']-ref['roc_auc']:+.4f})")
    print(f"    Recall:    {ref['recall']:.4f} → {m['recall']:.4f}  "
          f"({m['recall']-ref['recall']:+.4f})")

print(f"\n  Features novas que contribuíram:")
for f in novas_features:
    if f in importancias_rf.index:
        rank = importancias_rf.rank(ascending=False)[f]
        print(f"    {f:<35} → posição #{int(rank)} no ranking RF")

print(f"\n  Gráficos gerados: 24 a 28 em outputs/figures/")
print(f"  Métricas salvas:  outputs/metrics/comparacao_melhorias.csv")
print(f"\n✅ Análise de melhorias concluída!")