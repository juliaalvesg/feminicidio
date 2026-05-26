"""
04_knn_validacao.py
KNN — Validação dos Resultados
Projeto: Fatores de risco para feminicídio no Brasil
Disciplina: Ciência de Dados — Dom Helder Centro Universitário

Objetivo: Usar KNN para validar os resultados obtidos pela Árvore de Decisão.
          Se os dois modelos concordam, os resultados são mais confiáveis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.titlesize": 13})
FIGDIR = "outputs/figures"
METDIR = "outputs/metrics"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(METDIR, exist_ok=True)

print("=" * 60)
print("FASE 4 — KNN (VALIDAÇÃO)")
print("=" * 60)

# ════════════════════════════════════════════════════════════
# 1. CARREGAMENTO
# ════════════════════════════════════════════════════════════
print("\n[1/7] Carregando dados...")

df_smote = pd.read_csv("data/processed/pns_2019_smote.csv")
df_clean = pd.read_csv("data/processed/pns_2019_clean.csv")

TARGET = "RISCO_FEMINICIDIO"

X_smote = df_smote.drop(columns=[TARGET])
y_smote = df_smote[TARGET]

X_real = df_clean.drop(columns=[TARGET])
y_real = df_clean[TARGET]

# Divisão treino/teste (mesma seed da árvore — comparação justa)
X_train, X_val, y_train, y_val = train_test_split(
    X_smote, y_smote, test_size=0.3, random_state=42, stratify=y_smote
)
X_test = X_real
y_test = y_real

print(f"  Treino: {X_train.shape[0]:,} | Teste: {X_test.shape[0]:,}")

# ════════════════════════════════════════════════════════════
# 2. ENCONTRAR O MELHOR K (Elbow Method)
# ════════════════════════════════════════════════════════════
print("\n[2/7] Buscando melhor K (1 a 30)...")

cv_strat = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
k_range = range(1, 31)
scores_k = []

for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    score = cross_val_score(knn_temp, X_train, y_train, cv=cv_strat, scoring="f1").mean()
    scores_k.append(score)
    if k % 5 == 0:
        print(f"  K={k:2d} | F1 CV: {score:.4f}")

melhor_k = list(k_range)[np.argmax(scores_k)]
print(f"\n  ✓ Melhor K: {melhor_k} | Melhor F1 CV: {max(scores_k):.4f}")

# ── Gráfico: Elbow — Acurácia por K ─────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(list(k_range), scores_k, marker="o", color="coral",
        linewidth=2, markersize=5)
ax.axvline(melhor_k, color="steelblue", linestyle="--", linewidth=2,
           label=f"Melhor K = {melhor_k} (F1 = {max(scores_k):.4f})")
ax.set_title("F1-Score do KNN por Valor de K\n(Cross-Validation 10-Fold — base SMOTE)")
ax.set_xlabel("Número de Vizinhos (K)")
ax.set_ylabel("F1-Score Médio (CV)")
ax.set_xticks(list(k_range))
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGDIR}/17_knn_elbow.png")
plt.close()
print(f"  ✓ 17_knn_elbow.png")

# ════════════════════════════════════════════════════════════
# 3. TREINAMENTO COM MELHOR K
# ════════════════════════════════════════════════════════════
print(f"\n[3/7] Treinando KNN com K={melhor_k}...")

knn = KNeighborsClassifier(n_neighbors=melhor_k, metric="euclidean")
knn.fit(X_train, y_train)

# Salvar modelo
with open("data/processed/modelo_knn.pkl", "wb") as f:
    pickle.dump(knn, f)
print("  Modelo salvo em data/processed/modelo_knn.pkl")

# ════════════════════════════════════════════════════════════
# 4. AVALIAÇÃO
# ════════════════════════════════════════════════════════════
print("\n[4/7] Avaliando KNN...")

y_pred = knn.predict(X_test)
y_prob = knn.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

# Cross-validation na base real
cv_scores = cross_val_score(knn, X_real, y_real, cv=cv_strat, scoring="accuracy")

print(f"\n  ── Métricas no conjunto de teste ──")
print(f"  Acurácia:  {acc:.4f}")
print(f"  Precisão:  {prec:.4f}")
print(f"  Recall:    {rec:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print(f"  ROC-AUC:   {roc_auc:.4f}")
print(f"\n  ── Cross-Validation 10-fold ──")
print(f"  Acurácia CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

print(f"\n  ── Classification Report ──")
print(classification_report(y_test, y_pred, target_names=["Baixo Risco", "Alto Risco"]))

# Salvar métricas
metricas_knn = {
    "modelo": f"KNN (K={melhor_k})",
    "acuracia": acc,
    "precisao": prec,
    "recall": rec,
    "f1": f1,
    "roc_auc": roc_auc,
    "cv_acuracia_media": cv_scores.mean(),
    "cv_acuracia_std": cv_scores.std(),
    "melhor_k": melhor_k,
}
pd.DataFrame([metricas_knn]).to_csv(f"{METDIR}/metricas_knn.csv", index=False)

# ════════════════════════════════════════════════════════════
# 5. VISUALIZAÇÕES
# ════════════════════════════════════════════════════════════
print("\n[5/7] Gerando visualizações...")

# ── Gráfico A: Matriz de Confusão ───────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, ax=ax,
    display_labels=["Baixo Risco", "Alto Risco"],
    colorbar=False, cmap="Oranges"
)
ax.set_title(f"Matriz de Confusão\nKNN (K={melhor_k})")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/18_matriz_confusao_knn.png")
plt.close()
print(f"  ✓ 18_matriz_confusao_knn.png")

# ── Gráfico B: Curva ROC ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(
    y_test, y_prob, ax=ax,
    name=f"KNN K={melhor_k} (AUC = {roc_auc:.3f})",
    color="darkorange"
)
ax.plot([0, 1], [0, 1], "k--", label="Classificador Aleatório")
ax.set_title(f"Curva ROC — KNN (K={melhor_k})")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/19_roc_knn.png")
plt.close()
print(f"  ✓ 19_roc_knn.png")

# ── Gráfico C: Cross-validation por fold ────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(range(1, 11), cv_scores, color="coral", alpha=0.8, edgecolor="white")
ax.axhline(cv_scores.mean(), color="steelblue", linestyle="--",
           linewidth=2, label=f"Média: {cv_scores.mean():.4f}")
ax.fill_between(range(1, 11),
                cv_scores.mean() - cv_scores.std(),
                cv_scores.mean() + cv_scores.std(),
                alpha=0.15, color="steelblue", label=f"±1 Desvio Padrão")
ax.set_title(f"Acurácia por Fold — Cross-Validation 10-Fold\nKNN (K={melhor_k})")
ax.set_xlabel("Fold")
ax.set_ylabel("Acurácia")
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGDIR}/20_cv_knn.png")
plt.close()
print(f"  ✓ 20_cv_knn.png")

# ════════════════════════════════════════════════════════════
# 6. ANÁLISE DE CONCORDÂNCIA COM A ÁRVORE
# ════════════════════════════════════════════════════════════
print("\n[6/7] Verificando concordância com a Árvore de Decisão...")

# Carregar predições da árvore
with open("data/processed/modelo_arvore.pkl", "rb") as f:
    dt = pickle.load(f)

y_pred_dt = dt.predict(X_test)
concordancia = (y_pred == y_pred_dt).mean()
print(f"  Concordância entre KNN e Árvore: {concordancia:.4f} ({concordancia*100:.1f}%)")

# Casos onde os modelos discordam
discordantes = X_test[(y_pred != y_pred_dt)].copy()
discordantes["pred_knn"] = y_pred[(y_pred != y_pred_dt)]
discordantes["pred_arvore"] = y_pred_dt[(y_pred != y_pred_dt)]
discordantes["real"] = y_test[(y_pred != y_pred_dt)].values
print(f"  Casos discordantes: {len(discordantes):,} ({len(discordantes)/len(y_test)*100:.1f}%)")

discordantes.to_csv(f"{METDIR}/casos_discordantes.csv", index=False)

# ════════════════════════════════════════════════════════════
# 7. RESUMO
# ════════════════════════════════════════════════════════════
print("\n[7/7] Resumo...")

print("\n" + "=" * 60)
print("RESUMO FINAL — KNN")
print("=" * 60)
print(f"  Melhor K:       {melhor_k}")
print(f"  Métrica:        Distância Euclidiana")
print(f"  Acurácia:       {acc:.4f} ({acc*100:.2f}%)")
print(f"  F1-Score:       {f1:.4f}")
print(f"  ROC-AUC:        {roc_auc:.4f}")
print(f"  CV 10-fold:     {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Concordância:   {concordancia:.4f} com Árvore de Decisão")
print(f"\n  ✅ Execute: python src/05_comparacao.py")