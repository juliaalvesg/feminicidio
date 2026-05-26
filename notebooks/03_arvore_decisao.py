"""
03_arvore_decisao.py
Árvore de Decisão — Modelo Principal
Projeto: Fatores de risco para feminicídio no Brasil
Disciplina: Ciência de Dados — Dom Helder Centro Universitário

Objetivo: Classificar mulheres em alto/baixo risco de feminicídio
          e identificar quais fatores aumentam essa probabilidade.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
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
print("FASE 3 — ÁRVORE DE DECISÃO")
print("=" * 60)

# ════════════════════════════════════════════════════════════
# 1. CARREGAMENTO
# ════════════════════════════════════════════════════════════
print("\n[1/8] Carregando dados pré-processados...")

# Usamos a base com SMOTE para treino (balanceada)
df_smote = pd.read_csv("data/processed/pns_2019_smote.csv")

# Usamos a base sem SMOTE para avaliação final (dados reais)
df_clean = pd.read_csv("data/processed/pns_2019_clean.csv")

TARGET = "RISCO_FEMINICIDIO"

X_smote = df_smote.drop(columns=[TARGET])
y_smote = df_smote[TARGET]

X_real = df_clean.drop(columns=[TARGET])
y_real = df_clean[TARGET]

print(f"  Base SMOTE (treino): {X_smote.shape[0]:,} amostras")
print(f"  Base real (teste):   {X_real.shape[0]:,} amostras")

# ════════════════════════════════════════════════════════════
# 2. DIVISÃO TREINO / TESTE
# ════════════════════════════════════════════════════════════
print("\n[2/8] Dividindo treino/teste (70/30)...")

# Divisão na base SMOTE para treino
X_train, X_val, y_train, y_val = train_test_split(
    X_smote, y_smote, test_size=0.3, random_state=42, stratify=y_smote
)

# Teste final sempre na base real (sem SMOTE)
X_test = X_real
y_test = y_real

print(f"  Treino: {X_train.shape[0]:,} | Validação: {X_val.shape[0]:,} | Teste real: {X_test.shape[0]:,}")

# ════════════════════════════════════════════════════════════
# 3. OTIMIZAÇÃO DE HIPERPARÂMETROS (GridSearchCV)
# ════════════════════════════════════════════════════════════
print("\n[3/8] Otimizando hiperparâmetros (GridSearchCV)...")

param_grid = {
    "max_depth": [3, 4, 5, 6, 7],
    "min_samples_leaf": [5, 10, 20, 30],
    "criterion": ["gini", "entropy"],
}

cv_strat = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=cv_strat,
    scoring="f1",
    n_jobs=-1,
    verbose=0,
)
grid_search.fit(X_train, y_train)

print(f"  Melhores parâmetros: {grid_search.best_params_}")
print(f"  Melhor F1 (CV treino): {grid_search.best_score_:.4f}")

best_params = grid_search.best_params_

# ════════════════════════════════════════════════════════════
# 4. TREINAMENTO COM MELHORES PARÂMETROS
# ════════════════════════════════════════════════════════════
print("\n[4/8] Treinando modelo final...")

dt = DecisionTreeClassifier(
    max_depth=best_params["max_depth"],
    min_samples_leaf=best_params["min_samples_leaf"],
    criterion=best_params["criterion"],
    random_state=42,
)
dt.fit(X_train, y_train)

# Salvar modelo
with open("data/processed/modelo_arvore.pkl", "wb") as f:
    pickle.dump(dt, f)
print("  Modelo salvo em data/processed/modelo_arvore.pkl")

# ════════════════════════════════════════════════════════════
# 5. AVALIAÇÃO
# ════════════════════════════════════════════════════════════
print("\n[5/8] Avaliando modelo...")

# Predições no conjunto de teste real
y_pred = dt.predict(X_test)
y_prob = dt.predict_proba(X_test)[:, 1]

# Métricas
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

# Cross-validation 10-fold na base completa real
cv_scores = cross_val_score(dt, X_real, y_real, cv=cv_strat, scoring="accuracy")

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
metricas_dt = {
    "modelo": f"Árvore de Decisão (max_depth={best_params['max_depth']})",
    "acuracia": acc,
    "precisao": prec,
    "recall": rec,
    "f1": f1,
    "roc_auc": roc_auc,
    "cv_acuracia_media": cv_scores.mean(),
    "cv_acuracia_std": cv_scores.std(),
    "max_depth": best_params["max_depth"],
    "min_samples_leaf": best_params["min_samples_leaf"],
    "criterion": best_params["criterion"],
}
pd.DataFrame([metricas_dt]).to_csv(f"{METDIR}/metricas_arvore_decisao.csv", index=False)

# ════════════════════════════════════════════════════════════
# 6. VISUALIZAÇÕES
# ════════════════════════════════════════════════════════════
print("\n[6/8] Gerando visualizações...")

# ── Gráfico A: Matriz de Confusão ───────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, ax=ax,
    display_labels=["Baixo Risco", "Alto Risco"],
    colorbar=False, cmap="Blues"
)
ax.set_title("Matriz de Confusão\nÁrvore de Decisão")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/12_matriz_confusao_dt.png")
plt.close()
print(f"  ✓ 12_matriz_confusao_dt.png")

# ── Gráfico B: Curva ROC ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(
    y_test, y_prob, ax=ax,
    name=f"Árvore de Decisão (AUC = {roc_auc:.3f})",
    color="firebrick"
)
ax.plot([0, 1], [0, 1], "k--", label="Classificador Aleatório")
ax.set_title("Curva ROC — Árvore de Decisão")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/13_roc_arvore_decisao.png")
plt.close()
print(f"  ✓ 13_roc_arvore_decisao.png")

# ── Gráfico C: Importância dos Atributos (Top 20) ───────────
importancias = pd.Series(dt.feature_importances_, index=X_real.columns)
top20 = importancias.nlargest(20).sort_values()

# Limpar nomes para visualização (remover sufixos do one-hot)
def limpar_nome(nome):
    # Remove padrões como "_Sim", "_Não", "_Cônjuge..." que ficam após one-hot
    partes = nome.rsplit("_", 1)
    return partes[0] if len(partes) > 1 else nome

top20_clean = top20.copy()
top20_clean.index = [limpar_nome(n)[:55] for n in top20.index]

fig, ax = plt.subplots(figsize=(12, 8))
cores = ["#d32f2f" if v > top20.median() else "#1976D2" for v in top20.values]
top20_clean.plot(kind="barh", ax=ax, color=cores, edgecolor="white")
ax.set_title("Top 20 Fatores de Risco para Feminicídio\n(Importância pela Árvore de Decisão — Índice Gini)")
ax.set_xlabel("Importância (Gini)")
vermelho = mpatches.Patch(color="#d32f2f", label="Acima da mediana")
azul = mpatches.Patch(color="#1976D2", label="Abaixo da mediana")
ax.legend(handles=[vermelho, azul], loc="lower right")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/14_importancia_fatores.png")
plt.close()
print(f"  ✓ 14_importancia_fatores.png")

# Salvar tabela de importância completa (para o artigo)
df_import = pd.DataFrame({
    "Fator": importancias.index,
    "Importancia": importancias.values
}).sort_values("Importancia", ascending=False)
df_import.to_csv(f"{METDIR}/importancia_fatores.csv", index=False)

# ── Gráfico D: Visualização da Árvore ───────────────────────
fig, ax = plt.subplots(figsize=(28, 12))
plot_tree(
    dt,
    max_depth=3,  # mostra 3 níveis (legível)
    feature_names=X_real.columns,
    class_names=["Baixo Risco", "Alto Risco"],
    filled=True,
    rounded=True,
    impurity=True,
    proportion=False,
    ax=ax,
    fontsize=7,
)
ax.set_title("Árvore de Decisão — Fatores de Risco para Feminicídio\n(Visualização até profundidade 3)", fontsize=14)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/15_arvore_decisao_visual.png", dpi=120)
plt.close()
print(f"  ✓ 15_arvore_decisao_visual.png")

# ── Gráfico E: Validação cruzada (10-fold) ──────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(range(1, 11), cv_scores, color="steelblue", alpha=0.8, edgecolor="white")
ax.axhline(cv_scores.mean(), color="firebrick", linestyle="--",
           linewidth=2, label=f"Média: {cv_scores.mean():.4f}")
ax.fill_between(range(1, 11),
                cv_scores.mean() - cv_scores.std(),
                cv_scores.mean() + cv_scores.std(),
                alpha=0.15, color="firebrick", label=f"±1 Desvio Padrão")
ax.set_title("Acurácia por Fold — Cross-Validation 10-Fold\nÁrvore de Decisão")
ax.set_xlabel("Fold")
ax.set_ylabel("Acurácia")
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGDIR}/16_cv_arvore_decisao.png")
plt.close()
print(f"  ✓ 16_cv_arvore_decisao.png")

# ════════════════════════════════════════════════════════════
# 7. REGRAS DA ÁRVORE (para o artigo)
# ════════════════════════════════════════════════════════════
print("\n[7/8] Exportando regras da árvore (profundidade 4)...")

regras = export_text(dt, feature_names=list(X_real.columns), max_depth=4)
with open(f"{METDIR}/regras_arvore_decisao.txt", "w", encoding="utf-8") as f:
    f.write("REGRAS DA ÁRVORE DE DECISÃO\n")
    f.write("Projeto: Fatores de risco para feminicídio no Brasil\n")
    f.write(f"Parâmetros: {best_params}\n\n")
    f.write(regras)
print(f"  ✓ Regras salvas em outputs/metrics/regras_arvore_decisao.txt")

# ════════════════════════════════════════════════════════════
# 8. ANÁLISE DOS FATORES MAIS IMPORTANTES
# ════════════════════════════════════════════════════════════
print("\n[8/8] Análise qualitativa dos Top 5 fatores...")

top5 = importancias.nlargest(5)
print("\n  ── Top 5 Fatores de Risco ──")
for i, (fator, imp) in enumerate(top5.items(), 1):
    print(f"  {i}. {fator}")
    print(f"     Importância: {imp:.4f} ({imp*100:.2f}%)")

print("\n" + "=" * 60)
print("RESUMO FINAL — ÁRVORE DE DECISÃO")
print("=" * 60)
print(f"  Modelo:         DecisionTreeClassifier")
print(f"  Critério:       {best_params['criterion'].upper()}")
print(f"  Profundidade:   {best_params['max_depth']}")
print(f"  Min. folha:     {best_params['min_samples_leaf']}")
print(f"  Acurácia:       {acc:.4f} ({acc*100:.2f}%)")
print(f"  F1-Score:       {f1:.4f}")
print(f"  ROC-AUC:        {roc_auc:.4f}")
print(f"  CV 10-fold:     {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"\n  ✅ Execute: python src/04_knn_validacao.py")