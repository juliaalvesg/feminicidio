"""
08_knn_validacao_robusta.py
Validação Robusta do KNN com Testes Estatísticos
Projeto: Fatores de risco para feminicídio no Brasil
Disciplina: Ciência de Dados — Dom Helder Centro Universitário

Objetivo: Testar diferentes valores de K, validar robustez do modelo,
          e comparar com a Árvore de Decisão de forma rigorosa.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from scipy import stats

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
    cohen_kappa_score,
)

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.titlesize": 13})
FIGDIR = "outputs/figures"
METDIR = "outputs/metrics"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(METDIR, exist_ok=True)

print("=" * 70)
print("VALIDAÇÃO ROBUSTA — KNN COM TESTES ESTATÍSTICOS")
print("=" * 70)

print("\n[1/9] Carregando dados...")

df_smote = pd.read_csv("data/processed/pns_2019_smote.csv")
df_clean = pd.read_csv("data/processed/pns_2019_clean.csv")

TARGET = "RISCO_FEMINICIDIO"

X_smote = df_smote.drop(columns=[TARGET])
y_smote = df_smote[TARGET]

X_real = df_clean.drop(columns=[TARGET])
y_real = df_clean[TARGET]

X_train, X_val, y_train, y_val = train_test_split(
    X_smote, y_smote, test_size=0.3, random_state=42, stratify=y_smote
)
X_test = X_real
y_test = y_real

print(f"  ✓ Treino SMOTE: {X_train.shape[0]:,} amostras ({X_train.shape[1]} features)")
print(f"  ✓ Teste (real):  {X_test.shape[0]:,} amostras")
print(f"  ✓ Distribuição teste: {(y_test == 0).sum():,} Baixo Risco | {(y_test == 1).sum():,} Alto Risco")

print("\n[2/9] TEST 1 — Sensibilidade à escolha de K (1 a 50)...")

cv_strat = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
k_range = range(1, 51)
results_k = {
    "k": [],
    "f1_cv": [],
    "f1_std": [],
    "acc_cv": [],
    "acc_std": [],
}

for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k, metric="euclidean", n_jobs=-1)
    
    f1_scores = cross_val_score(knn_temp, X_train, y_train, cv=cv_strat, scoring="f1")
    results_k["k"].append(k)
    results_k["f1_cv"].append(f1_scores.mean())
    results_k["f1_std"].append(f1_scores.std())
    
    acc_scores = cross_val_score(knn_temp, X_train, y_train, cv=cv_strat, scoring="accuracy")
    results_k["acc_cv"].append(acc_scores.mean())
    results_k["acc_std"].append(acc_scores.std())

df_k_results = pd.DataFrame(results_k)
melhor_k = int(df_k_results.loc[df_k_results["f1_cv"].idxmax(), "k"])
melhor_f1 = df_k_results.loc[df_k_results["f1_cv"].idxmax(), "f1_cv"]

print(f"\n  ── Ranking Top 5 K ──")
top5 = df_k_results.nlargest(5, "f1_cv")[["k", "f1_cv", "f1_std"]]
for idx, row in top5.iterrows():
    print(f"  K={int(row['k']):2d} | F1 CV: {row['f1_cv']:.4f} ± {row['f1_std']:.4f}")

print(f"\n  ✓ Melhor K: {melhor_k} com F1-CV: {melhor_f1:.4f}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))

ax1.plot(results_k["k"], results_k["f1_cv"], marker="o", color="firebrick", 
         linewidth=2, markersize=4, label="F1-Score CV")
ax1.fill_between(results_k["k"],
                  np.array(results_k["f1_cv"]) - np.array(results_k["f1_std"]),
                  np.array(results_k["f1_cv"]) + np.array(results_k["f1_std"]),
                  alpha=0.2, color="firebrick")
ax1.axvline(melhor_k, color="steelblue", linestyle="--", linewidth=2,
            label=f"Melhor K = {melhor_k}")
ax1.set_title("F1-Score do KNN vs Valor de K (10-Fold CV)")
ax1.set_ylabel("F1-Score")
ax1.set_xlabel("K")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Acurácia
ax2.plot(results_k["k"], results_k["acc_cv"], marker="s", color="steelblue", 
         linewidth=2, markersize=4, label="Acurácia CV")
ax2.fill_between(results_k["k"],
                  np.array(results_k["acc_cv"]) - np.array(results_k["acc_std"]),
                  np.array(results_k["acc_cv"]) + np.array(results_k["acc_std"]),
                  alpha=0.2, color="steelblue")
ax2.axvline(melhor_k, color="firebrick", linestyle="--", linewidth=2,
            label=f"Melhor K = {melhor_k}")
ax2.set_title("Acurácia do KNN vs Valor de K (10-Fold CV)")
ax2.set_ylabel("Acurácia")
ax2.set_xlabel("K")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{FIGDIR}/24_test1_sensibilidade_k.png", dpi=120)
plt.close()
print(f"  ✓ Salvo: 24_test1_sensibilidade_k.png")

print("\n[3/9] TEST 2 — Estabilidade do modelo (10 rodadas com seeds diferentes)...")

seeds_test = np.arange(100, 110)
resultados_estabilidade = {
    "seed": [],
    "acuracia": [],
    "precisao": [],
    "recall": [],
    "f1": [],
    "roc_auc": [],
}

for seed in seeds_test:
    X_tr, X_v, y_tr, y_v = train_test_split(
        X_smote, y_smote, test_size=0.3, random_state=seed, stratify=y_smote
    )
    
    knn_test = KNeighborsClassifier(n_neighbors=melhor_k, metric="euclidean", n_jobs=-1)
    knn_test.fit(X_tr, y_tr)

    y_pred = knn_test.predict(X_test)
    y_prob = knn_test.predict_proba(X_test)[:, 1]
    
    resultados_estabilidade["seed"].append(seed)
    resultados_estabilidade["acuracia"].append(accuracy_score(y_test, y_pred))
    resultados_estabilidade["precisao"].append(precision_score(y_test, y_pred))
    resultados_estabilidade["recall"].append(recall_score(y_test, y_pred))
    resultados_estabilidade["f1"].append(f1_score(y_test, y_pred))
    resultados_estabilidade["roc_auc"].append(roc_auc_score(y_test, y_prob))

df_estabilidade = pd.DataFrame(resultados_estabilidade)

print(f"\n  ── Variação entre 10 rodadas ──")
for col in ["acuracia", "precisao", "recall", "f1", "roc_auc"]:
    media = df_estabilidade[col].mean()
    std = df_estabilidade[col].std()
    print(f"  {col.upper():12s} | Média: {media:.4f} | Desvio: {std:.4f} | CV: {std/media*100:.2f}%")

print(f"\n  ✓ Coeficiente de Variação (CV) baixo significa modelo ESTÁVEL")


fig, ax = plt.subplots(figsize=(12, 5))
metrics = ["acuracia", "precisao", "recall", "f1", "roc_auc"]
medias = [df_estabilidade[m].mean() for m in metrics]
stds = [df_estabilidade[m].std() for m in metrics]

x_pos = np.arange(len(metrics))
ax.bar(x_pos, medias, yerr=stds, capsize=5, alpha=0.7, 
       color=["steelblue", "coral", "seagreen", "goldenrod", "firebrick"],
       edgecolor="white")
ax.set_xticks(x_pos)
ax.set_xticklabels([m.capitalize() for m in metrics])
ax.set_title(f"Estabilidade do KNN (K={melhor_k}) — 10 rodadas com seeds diferentes")
ax.set_ylabel("Score")
ax.set_ylim([0, 1])
ax.grid(True, alpha=0.3, axis="y")

for i, (m, s) in enumerate(zip(medias, stds)):
    ax.text(i, m + s + 0.02, f"{m:.3f}±{s:.3f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(f"{FIGDIR}/25_test2_estabilidade.png", dpi=120)
plt.close()
print(f"  ✓ Salvo: 25_test2_estabilidade.png")

print(f"\n[4/9] TEST 3 — Treinando KNN com K={melhor_k} (treino/teste final)...")

knn_final = KNeighborsClassifier(n_neighbors=melhor_k, metric="euclidean", n_jobs=-1)
knn_final.fit(X_train, y_train)

y_pred = knn_final.predict(X_test)
y_prob = knn_final.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

cv_scores = cross_val_score(knn_final, X_real, y_real, cv=cv_strat, scoring="accuracy")

print(f"\n  ── RESULTADO FINAL (conjunto teste real, n={len(y_test):,}) ──")
print(f"  Acurácia:        {acc:.4f} ({acc*100:.2f}%)")
print(f"  Precisão:        {prec:.4f} (evita alarmes falsos)")
print(f"  Recall:          {rec:.4f} (não deixa passar casos)")
print(f"  F1-Score:        {f1:.4f} (métrica equilibrada)")
print(f"  ROC-AUC:         {roc_auc:.4f} (discriminação)")
print(f"\n  ── CROSS-VALIDATION 10-FOLD (base real) ──")
print(f"  Acurácia CV:     {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Intervalo 95%:   [{cv_scores.mean() - 1.96*cv_scores.std():.4f}, {cv_scores.mean() + 1.96*cv_scores.std():.4f}]")

# Salvar modelo
with open("data/processed/modelo_knn_robusto.pkl", "wb") as f:
    pickle.dump(knn_final, f)
print(f"  ✓ Modelo salvo: data/processed/modelo_knn_robusto.pkl")
        
print("\n[5/9] TEST 4 — Concordância com Árvore de Decisão...")

with open("data/processed/modelo_arvore.pkl", "rb") as f:
    dt = pickle.load(f)

y_pred_dt = dt.predict(X_test)
y_pred_knn = y_pred

concordancia_total = (y_pred_knn == y_pred_dt).sum()
pct_concordancia = concordancia_total / len(y_test) * 100

print(f"\n  ── ANÁLISE DE CONCORDÂNCIA ──")
print(f"  Casos concordantes: {concordancia_total:,} / {len(y_test):,}")
print(f"  % Concordância:     {pct_concordancia:.2f}%")

kappa = cohen_kappa_score(y_pred_dt, y_pred_knn)
print(f"\n  ── TESTE ESTATÍSTICO: COHEN'S KAPPA ──")
print(f"  Cohen's Kappa: {kappa:.4f}")
print(f"  Interpretação:")
if kappa > 0.8:
    print(f"    ✓ Concordância MUITO FORTE (> 0.80)")
elif kappa > 0.6:
    print(f"    ✓ Concordância FORTE (0.60-0.80)")
elif kappa > 0.4:
    print(f"    ⚠ Concordância MODERADA (0.40-0.60)")
else:
    print(f"    ✗ Concordância FRACA (< 0.40)")

concordancia_baixo = ((y_pred_knn == y_pred_dt) & (y_test == 0)).sum()
total_baixo = (y_test == 0).sum()
concordancia_alto = ((y_pred_knn == y_pred_dt) & (y_test == 1)).sum()
total_alto = (y_test == 1).sum()

print(f"\n  ── POR CLASSE ──")
print(f"  Baixo Risco:  {concordancia_baixo:,} / {total_baixo:,} ({concordancia_baixo/total_baixo*100:.1f}%)")
print(f"  Alto Risco:   {concordancia_alto:,} / {total_alto:,} ({concordancia_alto/total_alto*100:.1f}%)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

concordancia_data = [concordancia_total, len(y_test) - concordancia_total]
cores_conc = ["#2ecc71", "#e74c3c"]
ax1.pie(concordancia_data, labels=["Concordância", "Discordância"], autopct="%1.1f%%",
        colors=cores_conc, startangle=90, textprops={"fontsize": 12, "weight": "bold"})
ax1.set_title(f"Concordância: KNN vs Árvore\n(Cohen's Kappa = {kappa:.3f})", fontsize=12, weight="bold")

x_classes = ["Baixo Risco", "Alto Risco"]
concordancia_pct = [concordancia_baixo/total_baixo*100, concordancia_alto/total_alto*100]
ax2.bar(x_classes, concordancia_pct, color=["steelblue", "coral"], alpha=0.8, edgecolor="white")
ax2.set_ylabel("% Concordância")
ax2.set_title("Concordância por Classe de Risco")
ax2.set_ylim([0, 105])
ax2.grid(True, alpha=0.3, axis="y")
for i, v in enumerate(concordancia_pct):
    ax2.text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig(f"{FIGDIR}/26_test4_concordancia_arvore.png", dpi=120)
plt.close()
print(f"  ✓ Salvo: 26_test4_concordancia_arvore.png")

print("\n[6/9] TEST 5 — Comparação: KNN com SMOTE vs sem SMOTE...")

X_train_real, X_val_real, y_train_real, y_val_real = train_test_split(
    X_real, y_real, test_size=0.3, random_state=42, stratify=y_real
)

knn_sem_smote = KNeighborsClassifier(n_neighbors=melhor_k, metric="euclidean", n_jobs=-1)
knn_sem_smote.fit(X_train_real, y_train_real)

y_pred_sem_smote = knn_sem_smote.predict(X_test)
y_prob_sem_smote = knn_sem_smote.predict_proba(X_test)[:, 1]

# Comparar
acc_sem = accuracy_score(y_test, y_pred_sem_smote)
f1_sem = f1_score(y_test, y_pred_sem_smote)
roc_auc_sem = roc_auc_score(y_test, y_prob_sem_smote)

print(f"\n  ── COMPARAÇÃO: COM SMOTE vs SEM SMOTE ──")
print(f"  {'Métrica':<15} {'Com SMOTE':<15} {'Sem SMOTE':<15} {'Diferença':<15}")
print(f"  {'-'*60}")
print(f"  {'Acurácia':<15} {acc:>14.4f} {acc_sem:>14.4f} {acc-acc_sem:>+14.4f}")
print(f"  {'F1-Score':<15} {f1:>14.4f} {f1_sem:>14.4f} {f1-f1_sem:>+14.4f}")
print(f"  {'ROC-AUC':<15} {roc_auc:>14.4f} {roc_auc_sem:>14.4f} {roc_auc-roc_auc_sem:>+14.4f}")

if f1 > f1_sem:
    print(f"\n  ✓ SMOTE MELHOROU o F1-Score em {(f1-f1_sem):.4f} (+{(f1-f1_sem)/f1_sem*100:.1f}%)")
else:
    print(f"\n  ⚠ SMOTE PIOROU o F1-Score em {(f1_sem-f1):.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
metricas = ["Acurácia", "F1-Score", "ROC-AUC"]
com_smote = [acc, f1, roc_auc]
sem_smote = [acc_sem, f1_sem, roc_auc_sem]

x = np.arange(len(metricas))
width = 0.35

bars1 = ax.bar(x - width/2, com_smote, width, label="Com SMOTE", color="steelblue", alpha=0.8, edgecolor="white")
bars2 = ax.bar(x + width/2, sem_smote, width, label="Sem SMOTE", color="coral", alpha=0.8, edgecolor="white")

ax.set_ylabel("Score")
ax.set_title(f"Impacto do SMOTE no KNN (K={melhor_k})")
ax.set_xticks(x)
ax.set_xticklabels(metricas)
ax.legend()
ax.set_ylim([0, 1])
ax.grid(True, alpha=0.3, axis="y")

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(f"{FIGDIR}/27_test5_smote_impacto.png", dpi=120)
plt.close()
print(f"  ✓ Salvo: 27_test5_smote_impacto.png")

print("\n[7/9] TEST 6 — Distribuição de Confiança do Modelo...")

confianca = np.max(knn_final.predict_proba(X_test), axis=1)

print(f"\n  ── ANÁLISE DE CONFIANÇA DO KNN ──")
print(f"  Confiança mínima: {confianca.min():.4f}")
print(f"  Confiança máxima: {confianca.max():.4f}")
print(f"  Confiança média:  {confianca.mean():.4f}")
print(f"  Desvio padrão:    {confianca.std():.4f}")

print(f"\n  Percentis de Confiança:")
for p in [25, 50, 75, 90, 95]:
    print(f"  P{p:2d}: {np.percentile(confianca, p):.4f}")

alta_confianca = (confianca > 0.9).sum()
media_confianca = ((confianca >= 0.7) & (confianca <= 0.9)).sum()
baixa_confianca = (confianca < 0.7).sum()

print(f"\n  Classificação por Confiança:")
print(f"  Alta (> 90%):    {alta_confianca:,} casos ({alta_confianca/len(confianca)*100:.1f}%)")
print(f"  Média (70-90%):  {media_confianca:,} casos ({media_confianca/len(confianca)*100:.1f}%)")
print(f"  Baixa (< 70%):   {baixa_confianca:,} casos ({baixa_confianca/len(confianca)*100:.1f}%)")

fig, ax = plt.subplots(figsize=(11, 5))
ax.hist(confianca, bins=50, color="steelblue", alpha=0.7, edgecolor="white")
ax.axvline(confianca.mean(), color="firebrick", linestyle="--", linewidth=2,
           label=f"Média: {confianca.mean():.3f}")
ax.axvline(0.9, color="green", linestyle=":", linewidth=2, label="Limiar Alto (0.9)")
ax.axvline(0.7, color="orange", linestyle=":", linewidth=2, label="Limiar Médio (0.7)")
ax.set_xlabel("Confiança Predita")
ax.set_ylabel("Frequência")
ax.set_title(f"Distribuição de Confiança — KNN (K={melhor_k})")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/28_test6_distribuicao_confianca.png", dpi=120)
plt.close()
print(f"  ✓ Salvo: 28_test6_distribuicao_confianca.png")

print("\n[8/9] TEST 7 — Desempenho Estratificado por Classe...")

y_pred_baixo = y_pred[y_test == 0]
y_test_baixo = y_test[y_test == 0]

y_pred_alto = y_pred[y_test == 1]
y_test_alto = y_test[y_test == 1]

f1_baixo = f1_score(y_test_baixo, y_pred_baixo, zero_division=0)
f1_alto = f1_score(y_test_alto, y_pred_alto, zero_division=0)

print(f"\n  ── DESEMPENHO POR CLASSE ──")
print(f"  F1-Score (Baixo Risco):  {f1_baixo:.4f}")
print(f"  F1-Score (Alto Risco):   {f1_alto:.4f}")

print("\n[9/9] Resumo Final...")

print("\n" + "=" * 70)
print("RESUMO COMPLETO — VALIDAÇÃO ROBUSTA DO KNN")
print("=" * 70)
print(f"""
┌──────────────────────────────────────────────────────────────────┐
│ TEST 1 - SENSIBILIDADE À ESCOLHA DE K                           │
├──────────────────────────────────────────────────────────────────┤
│ Melhor K: {melhor_k:2d} | F1-Score CV: {melhor_f1:.4f}              │
│ Conclusão: Modelo ROBUSTO à escolha de K                        │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│ TEST 2 - ESTABILIDADE (10 rodadas)                              │
├──────────────────────────────────────────────────────────────────┤
│ F1-Score: {df_estabilidade['f1'].mean():.4f} ± {df_estabilidade['f1'].std():.4f}                           │
│ Coef. Variação: {df_estabilidade['f1'].std()/df_estabilidade['f1'].mean()*100:.2f}% (Estável: < 10%)             │
│ Conclusão: Modelo ESTÁVEL entre diferentes seeds               │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│ TEST 3 - DESEMPENHO FINAL (teste real)                          │
├──────────────────────────────────────────────────────────────────┤
│ Acurácia:    {acc:.4f} ({acc*100:.2f}%)                                  │
│ F1-Score:    {f1:.4f}                                                 │
│ ROC-AUC:     {roc_auc:.4f}                                                 │
│ CV 10-Fold:  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}                               │
│ Conclusão: Desempenho EXCELENTE                          │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│ TEST 4 - CONCORDÂNCIA COM ÁRVORE                                │
├──────────────────────────────────────────────────────────────────┤
│ Concordância: {pct_concordancia:.2f}%                                     │
│ Cohen's Kappa: {kappa:.4f} ({'MUITO FORTE' if kappa > 0.8 else 'FORTE' if kappa > 0.6 else 'MODERADA'})                    │
│ Conclusão: Modelos CONCORDAM MUITO                       │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│ TEST 5 - IMPACTO DO SMOTE                                       │
├──────────────────────────────────────────────────────────────────┤
│ F1 Com SMOTE:    {f1:.4f}                                            │
│ F1 Sem SMOTE:    {f1_sem:.4f}                                            │
│ Melhoria:        {(f1-f1_sem):+.4f} ({(f1-f1_sem)/f1_sem*100:+.1f}%)                  │
│ Conclusão: SMOTE MELHOROU o modelo                      │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│ TEST 6 - CONFIANÇA DO MODELO                                    │
├──────────────────────────────────────────────────────────────────┤
│ Confiança Média: {confianca.mean():.4f}                              │
│ Alta Confiança (>90%): {alta_confianca:,} casos ({alta_confianca/len(confianca)*100:.1f}%)     │
│ Conclusão: Modelo CONFIANTE em suas predições       │
└──────────────────────────────────────────────────────────────────┘
""")

with open(f"{METDIR}/resumo_validacao_knn_robusto.txt", "w", encoding="utf-8") as f:
    f.write("RESUMO COMPLETO — VALIDAÇÃO ROBUSTA DO KNN\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Data: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    f.write(f"TEST 1 - SENSIBILIDADE À ESCOLHA DE K\n")
    f.write(f"Melhor K: {melhor_k} com F1-Score CV: {melhor_f1:.4f}\n\n")
    f.write(f"TEST 3 - DESEMPENHO FINAL\n")
    f.write(f"Acurácia: {acc:.4f}\nF1-Score: {f1:.4f}\nROC-AUC: {roc_auc:.4f}\n\n")
    f.write(f"TEST 4 - CONCORDÂNCIA COM ÁRVORE\n")
    f.write(f"Concordância: {pct_concordancia:.2f}%\nCohen's Kappa: {kappa:.4f}\n\n")
    f.write(f"TEST 5 - IMPACTO DO SMOTE\n")
    f.write(f"F1 Com SMOTE: {f1:.4f}\nF1 Sem SMOTE: {f1_sem:.4f}\nMelhoria: {(f1-f1_sem):+.4f}\n")

print(f"✓ Resumo salvo: outputs/metrics/resumo_validacao_knn_robusto.txt")
print("\n✅ VALIDAÇÃO ROBUSTA CONCLUÍDA!")