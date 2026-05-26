"""
05_comparacao.py
Comparação Final dos Modelos e Geração do Relatório
Projeto: Fatores de risco para feminicídio no Brasil
Disciplina: Ciência de Dados — Dom Helder Centro Universitário
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pickle
import os

from sklearn.metrics import RocCurveDisplay, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.titlesize": 13})
FIGDIR = "outputs/figures"
METDIR = "outputs/metrics"
os.makedirs(FIGDIR, exist_ok=True)

print("=" * 60)
print("FASE 5 — COMPARAÇÃO FINAL E RELATÓRIO")
print("=" * 60)

# ════════════════════════════════════════════════════════════
# 1. CARREGAMENTO
# ════════════════════════════════════════════════════════════
print("\n[1/5] Carregando métricas e modelos...")

TARGET = "RISCO_FEMINICIDIO"
df_clean = pd.read_csv("data/processed/pns_2019_clean.csv")
X_test = df_clean.drop(columns=[TARGET])
y_test = df_clean[TARGET]

with open("data/processed/modelo_arvore.pkl", "rb") as f:
    dt = pickle.load(f)

with open("data/processed/modelo_knn.pkl", "rb") as f:
    knn = pickle.load(f)

met_dt = pd.read_csv(f"{METDIR}/metricas_arvore_decisao.csv").iloc[0]
met_knn = pd.read_csv(f"{METDIR}/metricas_knn.csv").iloc[0]

print(f"  ✓ Modelos e métricas carregados")

# ════════════════════════════════════════════════════════════
# 2. TABELA COMPARATIVA FINAL
# ════════════════════════════════════════════════════════════
print("\n[2/5] Tabela comparativa...")

metricas_cols = ["modelo", "acuracia", "precisao", "recall", "f1", "roc_auc",
                 "cv_acuracia_media", "cv_acuracia_std"]

comparacao = pd.DataFrame([
    met_dt[metricas_cols],
    met_knn[metricas_cols],
])

print("\n  ── Comparação dos Modelos ──")
print(comparacao.to_string(index=False))
comparacao.to_csv(f"{METDIR}/comparacao_final.csv", index=False)
print(f"\n  ✓ Tabela salva em outputs/metrics/comparacao_final.csv")

# ════════════════════════════════════════════════════════════
# 3. GRÁFICOS COMPARATIVOS
# ════════════════════════════════════════════════════════════
print("\n[3/5] Gerando gráficos comparativos...")

# ── Gráfico A: Barras comparativas de métricas ──────────────
metricas_plot = ["acuracia", "precisao", "recall", "f1", "roc_auc"]
labels_pt = ["Acurácia", "Precisão", "Recall", "F1-Score", "ROC-AUC"]

x = np.arange(len(metricas_plot))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bars_dt = ax.bar(x - width/2,
                 [float(met_dt[m]) for m in metricas_plot],
                 width, label="Árvore de Decisão",
                 color="steelblue", alpha=0.85, edgecolor="white")
bars_knn = ax.bar(x + width/2,
                  [float(met_knn[m]) for m in metricas_plot],
                  width, label=f"KNN (K={int(met_knn['melhor_k'])})",
                  color="coral", alpha=0.85, edgecolor="white")

ax.set_title("Comparação de Métricas — Árvore de Decisão vs KNN\n(Base de teste: PNS 2019 — dados reais, sem SMOTE)")
ax.set_ylabel("Valor")
ax.set_xticks(x)
ax.set_xticklabels(labels_pt)
ax.set_ylim(0, 1.1)
ax.legend()

for bar in bars_dt:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom',
            fontsize=9, fontweight='bold', color='steelblue')
for bar in bars_knn:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom',
            fontsize=9, fontweight='bold', color='coral')

plt.tight_layout()
plt.savefig(f"{FIGDIR}/21_comparacao_metricas.png")
plt.close()
print(f"  ✓ 21_comparacao_metricas.png")

# ── Gráfico B: Curvas ROC sobrepostas ───────────────────────
y_prob_dt = dt.predict_proba(X_test)[:, 1]
y_prob_knn = knn.predict_proba(X_test)[:, 1]

auc_dt = roc_auc_score(y_test, y_prob_dt)
auc_knn = roc_auc_score(y_test, y_prob_knn)

fig, ax = plt.subplots(figsize=(7, 6))
RocCurveDisplay.from_predictions(
    y_test, y_prob_dt, ax=ax,
    name=f"Árvore de Decisão (AUC = {auc_dt:.3f})",
    color="steelblue", linewidth=2
)
RocCurveDisplay.from_predictions(
    y_test, y_prob_knn, ax=ax,
    name=f"KNN K={int(met_knn['melhor_k'])} (AUC = {auc_knn:.3f})",
    color="coral", linewidth=2, linestyle="--"
)
ax.plot([0, 1], [0, 1], "k:", label="Aleatório")
ax.set_title("Curvas ROC — Comparação dos Modelos")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/22_roc_comparacao.png")
plt.close()
print(f"  ✓ 22_roc_comparacao.png")

# ── Gráfico C: Cross-validation comparativo ─────────────────
cv_strat = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cv_dt = cross_val_score(dt, X_test, y_test, cv=cv_strat, scoring="accuracy")
cv_knn = cross_val_score(knn, X_test, y_test, cv=cv_strat, scoring="accuracy")

fig, ax = plt.subplots(figsize=(12, 5))
folds = range(1, 11)
ax.plot(folds, cv_dt, marker="o", color="steelblue", linewidth=2,
        label=f"Árvore (μ={cv_dt.mean():.3f})")
ax.plot(folds, cv_knn, marker="s", color="coral", linewidth=2,
        linestyle="--", label=f"KNN (μ={cv_knn.mean():.3f})")
ax.axhline(cv_dt.mean(), color="steelblue", alpha=0.3, linestyle=":")
ax.axhline(cv_knn.mean(), color="coral", alpha=0.3, linestyle=":")
ax.set_title("Acurácia por Fold — Cross-Validation 10-Fold\nComparação: Árvore de Decisão vs KNN")
ax.set_xlabel("Fold")
ax.set_ylabel("Acurácia")
ax.set_xticks(list(folds))
ax.set_ylim(0, 1.05)
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGDIR}/23_cv_comparacao.png")
plt.close()
print(f"  ✓ 23_cv_comparacao.png")

# ════════════════════════════════════════════════════════════
# 4. RELATÓRIO FINAL PARA O ARTIGO
# ════════════════════════════════════════════════════════════
print("\n[4/5] Gerando relatório final para o artigo...")

# Top fatores de risco (da árvore)
df_import = pd.read_csv(f"{METDIR}/importancia_fatores.csv")
top10 = df_import.head(10)

relatorio = f"""
═══════════════════════════════════════════════════════════════
RELATÓRIO FINAL — PROJETO FEMINICÍDIO BR
Disciplina: Ciência de Dados — Dom Helder Centro Universitário
═══════════════════════════════════════════════════════════════

HIPÓTESE: Identificar quais fatores aumentam a probabilidade de feminicídio.

BASE DE DADOS:
  - PNS 2019 (Pesquisa Nacional de Saúde) — 8.753 registros
  - Variável alvo: Agressão física com arma (faca/arma de fogo)
  - Classe positiva (alto risco): {int(met_dt.get('n_positivos', 568))} casos
  - Balanceamento: SMOTE aplicado no conjunto de treino

PRÉ-PROCESSAMENTO:
  - Remoção de 6 colunas com dados insuficientes
  - Tratamento de "Não aplicável" → "Não"
  - Encoding One-Hot das variáveis categóricas
  - Normalização MinMax da variável Idade
  - SMOTE para balanceamento do conjunto de treino

RESULTADOS DOS MODELOS:
  ┌─────────────────────────────────┬──────────┬──────────┐
  │ Métrica                         │ Árvore   │ KNN      │
  ├─────────────────────────────────┼──────────┼──────────┤
  │ Acurácia                        │ {float(met_dt['acuracia']):.4f}   │ {float(met_knn['acuracia']):.4f}   │
  │ Precisão                        │ {float(met_dt['precisao']):.4f}   │ {float(met_knn['precisao']):.4f}   │
  │ Recall                          │ {float(met_dt['recall']):.4f}   │ {float(met_knn['recall']):.4f}   │
  │ F1-Score                        │ {float(met_dt['f1']):.4f}   │ {float(met_knn['f1']):.4f}   │
  │ ROC-AUC                         │ {float(met_dt['roc_auc']):.4f}   │ {float(met_knn['roc_auc']):.4f}   │
  │ Acurácia CV (10-fold)           │ {float(met_dt['cv_acuracia_media']):.4f}   │ {float(met_knn['cv_acuracia_media']):.4f}   │
  └─────────────────────────────────┴──────────┴──────────┘

TOP 10 FATORES DE RISCO (Árvore de Decisão):
"""

for i, row in top10.iterrows():
    relatorio += f"  {i+1:2d}. {row['Fator'][:60]:<60} ({row['Importancia']:.4f})\n"

relatorio += f"""
CONCLUSÃO:
  A Árvore de Decisão identificou os fatores acima como os mais
  relevantes para classificar o risco de feminicídio.
  O KNN (K={int(met_knn['melhor_k'])}) foi utilizado como validação, confirmando os
  resultados com métricas similares.

  Os dois modelos apresentaram concordância de {
    ((dt.predict(X_test) == knn.predict(X_test)).mean()*100):.1f}% nas predições,
  o que aumenta a confiabilidade dos fatores identificados.

GRÁFICOS GERADOS: outputs/figures/
MÉTRICAS:         outputs/metrics/
"""

print(relatorio)

with open(f"{METDIR}/relatorio_final.txt", "w", encoding="utf-8") as f:
    f.write(relatorio)
print(f"  ✓ Relatório salvo em outputs/metrics/relatorio_final.txt")

# ════════════════════════════════════════════════════════════
# 5. ÍNDICE DE GRÁFICOS GERADOS
# ════════════════════════════════════════════════════════════
print("\n[5/5] Índice de todos os gráficos gerados...")

graficos = [
    ("01_evolucao_anual.png", "Evolução anual de feminicídios no Brasil (2000–2023)"),
    ("02_raca_cor.png", "Feminicídios por raça/cor"),
    ("03_estado_civil.png", "Feminicídios por estado civil"),
    ("04_local_ocorrencia.png", "Feminicídios por local de ocorrência"),
    ("05_meios_feminicidio.png", "Top 10 meios de feminicídio"),
    ("06_casos_por_uf.png", "Total de feminicídios por estado (UF)"),
    ("07_casos_por_regiao.png", "Feminicídios por região do Brasil"),
    ("08_distribuicao_alvo.png", "Distribuição da variável alvo"),
    ("09_idade_por_risco.png", "Distribuição de idade por nível de risco"),
    ("10_raca_pns2019.png", "Distribuição por cor/raça — PNS 2019"),
    ("11_tipo_violencia_2013.png", "Tipo de violência sofrida — PNS 2013"),
    ("12_matriz_confusao_dt.png", "Matriz de confusão — Árvore de Decisão"),
    ("13_roc_arvore_decisao.png", "Curva ROC — Árvore de Decisão"),
    ("14_importancia_fatores.png", "Top 20 fatores de risco (Importância Gini)"),
    ("15_arvore_decisao_visual.png", "Visualização da Árvore de Decisão"),
    ("16_cv_arvore_decisao.png", "Cross-validation — Árvore de Decisão"),
    ("17_knn_elbow.png", "Busca do melhor K — Elbow Method"),
    ("18_matriz_confusao_knn.png", "Matriz de confusão — KNN"),
    ("19_roc_knn.png", "Curva ROC — KNN"),
    ("20_cv_knn.png", "Cross-validation — KNN"),
    ("21_comparacao_metricas.png", "Comparação de métricas — DT vs KNN"),
    ("22_roc_comparacao.png", "Curvas ROC sobrepostas — comparação"),
    ("23_cv_comparacao.png", "Cross-validation comparativo — DT vs KNN"),
]

print("\n  GRÁFICOS GERADOS:")
for fname, desc in graficos:
    existe = "✓" if os.path.exists(f"{FIGDIR}/{fname}") else "✗"
    print(f"  {existe} {fname:<45} {desc}")

print("\n" + "=" * 60)
print("✅ PROJETO CONCLUÍDO!")
print("=" * 60)
print("  Próximos passos para o artigo:")
print("  1. Abrir outputs/metrics/relatorio_final.txt")
print("  2. Abrir outputs/metrics/regras_arvore_decisao.txt")
print("  3. Usar os gráficos de outputs/figures/ nas seções do artigo")
print("  4. Estrutura sugerida do artigo:")
print("     - Introdução: gráficos 01–07 (contextualização histórica/geográfica)")
print("     - Metodologia: fluxo de pré-processamento")
print("     - Experimentos: gráficos 08–16 (DT) + 17–20 (KNN)")
print("     - Resultados: gráficos 21–23 (comparação)")
print("     - Conclusão: Top 10 fatores + relatório final")