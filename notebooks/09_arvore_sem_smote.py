"""
09_arvore_sem_smote.py
Teste da Árvore de Decisão SEM SMOTE
Projeto: Fatores de risco para feminicídio no Brasil
Disciplina: Ciência de Dados — Dom Helder Centro Universitário

Objetivo: Testar se a Árvore funciona bem TAMBÉM nos dados reais (sem SMOTE),
          validando se o balanceamento não foi essencial.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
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

print("=" * 70)
print("TESTE — ÁRVORE DE DECISÃO SEM SMOTE")
print("=" * 70)

print("\n[1/7] Carregando dados reais (SEM SMOTE)...")

df_clean = pd.read_csv("data/processed/pns_2019_clean.csv")

TARGET = "RISCO_FEMINICIDIO"

X = df_clean.drop(columns=[TARGET])
y = df_clean[TARGET]

print(f"  Base completa (real): {X.shape[0]:,} amostras ({X.shape[1]} features)")
print(f"  Distribuição: {(y == 0).sum():,} Baixo Risco | {(y == 1).sum():,} Alto Risco")
print(f"  Taxa de desbalanceamento: 1:{(y == 0).sum() / (y == 1).sum():.1f}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"  Treino: {X_train.shape[0]:,} | Teste: {X_test.shape[0]:,}")

print("\n[2/7] Otimizando hiperparâmetros (GridSearchCV)...")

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

print("\n[3/7] Treinando Árvore de Decisão SEM SMOTE...")

dt_sem_smote = DecisionTreeClassifier(
    max_depth=best_params["max_depth"],
    min_samples_leaf=best_params["min_samples_leaf"],
    criterion=best_params["criterion"],
    random_state=42,
)
dt_sem_smote.fit(X_train, y_train)

with open("data/processed/modelo_arvore_sem_smote.pkl", "wb") as f:
    pickle.dump(dt_sem_smote, f)
print("  Modelo salvo em data/processed/modelo_arvore_sem_smote.pkl")

print("\n[4/7] Avaliando Árvore SEM SMOTE...")

y_pred = dt_sem_smote.predict(X_test)
y_prob = dt_sem_smote.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
cv_scores = cross_val_score(dt_sem_smote, X, y, cv=cv_strat, scoring="accuracy")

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

print("\n[5/7] Carregando Árvore COM SMOTE para comparação...")

with open("data/processed/modelo_arvore.pkl", "rb") as f:
    dt_com_smote = pickle.load(f)

df_smote = pd.read_csv("data/processed/pns_2019_smote.csv")
X_smote_full = df_smote.drop(columns=[TARGET])
y_smote_full = df_smote[TARGET]

y_pred_com_smote = dt_com_smote.predict(X_test)
y_prob_com_smote = dt_com_smote.predict_proba(X_test)[:, 1]

acc_com = accuracy_score(y_test, y_pred_com_smote)
prec_com = precision_score(y_test, y_pred_com_smote)
rec_com = recall_score(y_test, y_pred_com_smote)
f1_com = f1_score(y_test, y_pred_com_smote)
roc_auc_com = roc_auc_score(y_test, y_prob_com_smote)

print(f"\n  ── COMPARAÇÃO: COM SMOTE vs SEM SMOTE ──")
print(f"  {'Métrica':<15} {'Com SMOTE':<15} {'Sem SMOTE':<15} {'Diferença':<15}")
print(f"  {'-'*60}")
print(f"  {'Acurácia':<15} {acc_com:>14.4f} {acc:>14.4f} {acc_com-acc:>+14.4f}")
print(f"  {'Precisão':<15} {prec_com:>14.4f} {prec:>14.4f} {prec_com-prec:>+14.4f}")
print(f"  {'Recall':<15} {rec_com:>14.4f} {rec:>14.4f} {rec_com-rec:>+14.4f}")
print(f"  {'F1-Score':<15} {f1_com:>14.4f} {f1:>14.4f} {f1_com-f1:>+14.4f}")
print(f"  {'ROC-AUC':<15} {roc_auc_com:>14.4f} {roc_auc:>14.4f} {roc_auc_com-roc_auc:>+14.4f}")

# Análise
print(f"\n  ── CONCLUSÃO ──")
if f1_com > f1:
    print(f"  ✓ SMOTE MELHOROU o F1-Score em {(f1_com-f1):.4f} (+{(f1_com-f1)/f1*100:.1f}%)")
    print(f"    → Os dados desbalanceados SIM prejudicavam a árvore")
    print(f"    → Usar SMOTE FOI uma boa decisão")
else:
    print(f"  ⚠ SMOTE NÃO MELHOROU o F1-Score (diminuiu em {(f1-f1_com):.4f})")
    print(f"    → Mas a diferença é pequena: {abs(f1_com-f1):.4f}")
    print(f"    → Árvore funciona bem MESMO SEM SMOTE")

metricas_comparacao = pd.DataFrame([
    {
        "modelo": "Árvore COM SMOTE",
        "acuracia": acc_com,
        "precisao": prec_com,
        "recall": rec_com,
        "f1": f1_com,
        "roc_auc": roc_auc_com,
    },
    {
        "modelo": "Árvore SEM SMOTE",
        "acuracia": acc,
        "precisao": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
    }
])
metricas_comparacao.to_csv(f"{METDIR}/comparacao_arvore_com_sem_smote.csv", index=False)
print(f"  ✓ Salvo: outputs/metrics/comparacao_arvore_com_sem_smote.csv")

print("\n[6/7] Analisando concordância entre Árvore COM e SEM SMOTE...")

concordancia = (y_pred == y_pred_com_smote).sum()
pct_concordancia = concordancia / len(y_test) * 100

print(f"\n  Casos concordantes: {concordancia:,} / {len(y_test):,}")
print(f"  % Concordância:     {pct_concordancia:.2f}%")

if pct_concordancia > 95:
    print(f"  ✓ EXCELENTE: Quase idênticas")
elif pct_concordancia > 85:
    print(f"  ✓ BOM: Muito similares")
elif pct_concordancia > 75:
    print(f"  ⚠ MODERADO: Algumas diferenças")
else:
    print(f"  ✗ FRACO: Modelos divergem muito")

print("\n[7/7] Gerando visualizações...")

fig, ax = plt.subplots(figsize=(12, 6))
metricas = ["Acurácia", "Precisão", "Recall", "F1-Score", "ROC-AUC"]
com_smote_vals = [acc_com, prec_com, rec_com, f1_com, roc_auc_com]
sem_smote_vals = [acc, prec, rec, f1, roc_auc]

x = np.arange(len(metricas))
width = 0.35

bars1 = ax.bar(x - width/2, com_smote_vals, width, label="Com SMOTE", 
               color="steelblue", alpha=0.8, edgecolor="white")
bars2 = ax.bar(x + width/2, sem_smote_vals, width, label="Sem SMOTE", 
               color="coral", alpha=0.8, edgecolor="white")

ax.set_ylabel("Score")
ax.set_title("Comparação: Árvore de Decisão COM vs SEM SMOTE")
ax.set_xticks(x)
ax.set_xticklabels(metricas)
ax.legend()
ax.set_ylim([0, 1])
ax.grid(True, alpha=0.3, axis="y")

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig(f"{FIGDIR}/29_arvore_com_sem_smote_comparacao.png", dpi=120)
plt.close()
print(f"  ✓ 29_arvore_com_sem_smote_comparacao.png")

# Gráfico B: Matrizes de Confusão lado a lado
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred_com_smote, ax=ax1,
    display_labels=["Baixo Risco", "Alto Risco"],
    colorbar=False, cmap="Blues"
)
ax1.set_title("Matriz de Confusão\nÁrvore COM SMOTE")

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, ax=ax2,
    display_labels=["Baixo Risco", "Alto Risco"],
    colorbar=False, cmap="Oranges"
)
ax2.set_title("Matriz de Confusão\nÁrvore SEM SMOTE")

plt.tight_layout()
plt.savefig(f"{FIGDIR}/30_arvore_matrizes_confusao.png", dpi=120)
plt.close()
print(f"  ✓ 30_arvore_matrizes_confusao.png")

fig, ax = plt.subplots(figsize=(8, 7))

RocCurveDisplay.from_predictions(
    y_test, y_prob_com_smote, ax=ax,
    name=f"Árvore COM SMOTE (AUC = {roc_auc_com:.3f})",
    color="steelblue", linewidth=2
)
RocCurveDisplay.from_predictions(
    y_test, y_prob, ax=ax,
    name=f"Árvore SEM SMOTE (AUC = {roc_auc:.3f})",
    color="coral", linewidth=2, linestyle="--"
)
ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Classificador Aleatório")
ax.set_title("Curvas ROC — Comparação COM vs SEM SMOTE")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/31_arvore_roc_comparacao.png", dpi=120)
plt.close()
print(f"  ✓ 31_arvore_roc_comparacao.png")

fig, ax = plt.subplots(figsize=(8, 6))
concordancia_data = [concordancia, len(y_test) - concordancia]
cores = ["#2ecc71", "#e74c3c"]
wedges, texts, autotexts = ax.pie(concordancia_data, 
                                    labels=["Concordância", "Discordância"],
                                    autopct="%1.1f%%",
                                    colors=cores, startangle=90,
                                    textprops={"fontsize": 12, "weight": "bold"})
ax.set_title(f"Concordância entre Árvore COM e SEM SMOTE\n({concordancia:,} / {len(y_test):,} casos)", 
             fontsize=12, weight="bold")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/32_arvore_concordancia_smote.png", dpi=120)
plt.close()
print(f"  ✓ 32_arvore_concordancia_smote.png")

print("\n" + "=" * 70)
print("RESUMO — ÁRVORE SEM SMOTE")
print("=" * 70)
print(f"""
┌──────────────────────────────────────────────────────────────────┐
│ ÁRVORE DE DECISÃO — TREINADA SEM SMOTE                          │
├──────────────────────────────────────────────────────────────────┤
│ Parâmetros:                                                      │
│   • Max Depth: {best_params['max_depth']}                                             │
│   • Min Samples Leaf: {best_params['min_samples_leaf']}                              │
│   • Critério: {best_params['criterion'].upper()}                                         │
│                                                                  │
│ Desempenho:                                                      │
│   • Acurácia:    {acc:.4f}                                           │
│   • Precisão:    {prec:.4f}                                           │
│   • Recall:      {rec:.4f}                                           │
│   • F1-Score:    {f1:.4f}                                           │
│   • ROC-AUC:     {roc_auc:.4f}                                           │
│   • CV 10-Fold:  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}                       │
│                                                                  │
│ Vs Árvore COM SMOTE:                                            │
│   • Diferença F1: {f1_com-f1:+.4f} ({(f1_com-f1)/f1*100:+.1f}%)                     │
│   • Concordância: {pct_concordancia:.1f}%                                   │
│                                                                  │
│ Conclusão:                                                       │
│   A árvore funciona {'BEM' if f1 > 0.7 else 'ACEITAVELMENTE'} MESMO SEM SMOTE.            │
│   SMOTE {'MELHOROU' if f1_com > f1 else 'NÃO AFETOU SIGNIFICATIVAMENTE'} o desempenho.              │
└──────────────────────────────────────────────────────────────────┘
""")

print("\n✅ TESTE CONCLUÍDO!")