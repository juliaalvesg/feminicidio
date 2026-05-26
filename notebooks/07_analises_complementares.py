"""
07_analises_complementares.py
Analises Complementares — Perfil Demografico, Agressor, Local, Regras e Comparacao Temporal
Projeto: Fatores de risco para feminicidio no Brasil
Disciplina: Ciencia de Dados — Dom Helder Centro Universitario

O que este arquivo faz:
  1. Perfil demografico dos grupos de risco (idade, raca, UF, area)
  2. Analise do agressor — quem pratica a violencia de maior risco
  3. Analise do local da violencia
  4. Interpretacao das regras da arvore em linguagem humana
  5. Analise dos casos discordantes entre os modelos
  6. Comparacao de perfil PNS 2013 vs 2019
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pickle
import os

from sklearn.tree import export_text

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.titlesize": 13})
FIGDIR = "outputs/figures"
METDIR = "outputs/metrics"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(METDIR, exist_ok=True)

print("=" * 60)
print("FASE 7 — ANALISES COMPLEMENTARES")
print("=" * 60)

# ════════════════════════════════════════════════════════════
# CARREGAMENTO
# ════════════════════════════════════════════════════════════
print("\nCarregando dados...")

df_raw = pd.read_csv("data/raw/pns_violencia_fem_2019.csv", encoding="utf-8")
df_2013 = pd.read_csv("data/raw/pns_violencia_fem_2013.csv", encoding="utf-8")

# Recriar variavel alvo na base bruta para cruzamentos
INDICADORES = {
    "Agressão física com arma (faca, arma de fogo)": "Sim",
    "Agressão física: estrangular/asfixiar/queimar": "Sim",
    "Ameaça contra pessoa importante (12 meses)": "Sim",
    "Violência sexual na vida: ameaça/forçar ato sexual": "Sim",
}
cond = pd.Series(False, index=df_raw.index)
for col, val in INDICADORES.items():
    cond = cond | (df_raw[col] == val)
df_raw["RISCO"] = cond.astype(int)
df_raw["GRUPO"] = df_raw["RISCO"].map({1: "Alto Risco", 0: "Baixo Risco"})

alto  = df_raw[df_raw["RISCO"] == 1]
baixo = df_raw[df_raw["RISCO"] == 0]

print(f"  PNS 2019: {len(df_raw):,} mulheres | Alto: {len(alto):,} | Baixo: {len(baixo):,}")
print(f"  PNS 2013: {len(df_2013):,} mulheres")

# ════════════════════════════════════════════════════════════
# ANALISE 1 — PERFIL DEMOGRAFICO POR GRUPO DE RISCO
# ════════════════════════════════════════════════════════════
print("\n[1/6] Perfil demografico por grupo de risco...")

# ── Grafico 29: Distribuicao de idade por grupo ──────────────
bins  = [18, 25, 30, 35, 40, 45, 50, 55, 60, 99]
labels_idade = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60+"]

df_raw["faixa_etaria"] = pd.cut(df_raw["Idade"], bins=bins, labels=labels_idade, right=False)

tabela_idade = df_raw.groupby(["faixa_etaria", "GRUPO"], observed=True).size().unstack(fill_value=0)
tabela_idade_pct = tabela_idade.div(tabela_idade.sum(axis=1), axis=0).mul(100).round(1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

tabela_idade.plot(kind="bar", ax=axes[0], color=["#90CAF9", "#EF9A9A"], edgecolor="white", width=0.7)
axes[0].set_title("Quantidade por Faixa Etaria e Grupo de Risco")
axes[0].set_xlabel("Faixa Etaria")
axes[0].set_ylabel("Quantidade de mulheres")
axes[0].tick_params(axis="x", rotation=30)
axes[0].legend(title="Grupo")

tabela_idade_pct["Alto Risco"].plot(kind="bar", ax=axes[1], color="#EF9A9A", edgecolor="white", width=0.7)
axes[1].axhline(df_raw["RISCO"].mean() * 100, color="black", linestyle="--",
                linewidth=1.5, label=f"Media geral ({df_raw['RISCO'].mean()*100:.1f}%)")
axes[1].set_title("% de Alto Risco por Faixa Etaria")
axes[1].set_xlabel("Faixa Etaria")
axes[1].set_ylabel("% Alto Risco na faixa")
axes[1].tick_params(axis="x", rotation=30)
axes[1].legend()

plt.suptitle("Perfil de Risco por Faixa Etaria — PNS 2019", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/29_perfil_idade_risco.png")
plt.close()
print(f"  Faixa etaria com maior % de alto risco: "
      f"{tabela_idade_pct['Alto Risco'].idxmax()} "
      f"({tabela_idade_pct['Alto Risco'].max():.1f}%)")
print(f"  Faixa etaria com menor % de alto risco: "
      f"{tabela_idade_pct['Alto Risco'].idxmin()} "
      f"({tabela_idade_pct['Alto Risco'].min():.1f}%)")
print(f"  ✓ 29_perfil_idade_risco.png")

# ── Grafico 30: Risco por raca/cor ───────────────────────────
raca_grupo = df_raw.groupby(["Cor ou raça", "GRUPO"]).size().unstack(fill_value=0)
raca_pct   = raca_grupo.div(raca_grupo.sum(axis=1), axis=0).mul(100).round(1)
raca_pct   = raca_pct.sort_values("Alto Risco", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

raca_grupo.loc[raca_pct.index].plot(kind="bar", ax=axes[0],
    color=["#90CAF9", "#EF9A9A"], edgecolor="white", width=0.7)
axes[0].set_title("Quantidade por Raca/Cor e Grupo de Risco")
axes[0].set_xlabel("")
axes[0].set_ylabel("Quantidade")
axes[0].tick_params(axis="x", rotation=25)
axes[0].legend(title="Grupo")

raca_pct["Alto Risco"].plot(kind="bar", ax=axes[1], color="#EF9A9A", edgecolor="white", width=0.7)
axes[1].axhline(df_raw["RISCO"].mean() * 100, color="black", linestyle="--",
                linewidth=1.5, label=f"Media geral ({df_raw['RISCO'].mean()*100:.1f}%)")
axes[1].set_title("% de Alto Risco por Raca/Cor")
axes[1].set_xlabel("")
axes[1].set_ylabel("% Alto Risco")
axes[1].tick_params(axis="x", rotation=25)
axes[1].legend()

plt.suptitle("Perfil de Risco por Raca/Cor — PNS 2019", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/30_perfil_raca_risco.png")
plt.close()

print(f"\n  Taxa de alto risco por raca/cor:")
for raca, pct in raca_pct["Alto Risco"].items():
    print(f"    {raca:<12}: {pct:.1f}%")
print(f"  ✓ 30_perfil_raca_risco.png")

# ── Grafico 31: Risco por area (urbano/rural) ────────────────
area_pct = df_raw.groupby("Área")["RISCO"].mean().mul(100).round(1)

fig, ax = plt.subplots(figsize=(6, 4))
area_pct.plot(kind="bar", ax=ax, color=["#EF9A9A", "#90CAF9"], edgecolor="white", width=0.5)
ax.axhline(df_raw["RISCO"].mean() * 100, color="black", linestyle="--",
           linewidth=1.5, label=f"Media geral ({df_raw['RISCO'].mean()*100:.1f}%)")
ax.set_title("% de Alto Risco por Area — Urbano vs Rural")
ax.set_xlabel("")
ax.set_ylabel("% Alto Risco")
ax.tick_params(axis="x", rotation=0)
ax.legend()
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{bar.get_height():.1f}%", ha="center", va="bottom", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/31_perfil_area_risco.png")
plt.close()
print(f"\n  Risco urbano: {area_pct.get('Urbano', 0):.1f}% | Rural: {area_pct.get('Rural', 0):.1f}%")
print(f"  ✓ 31_perfil_area_risco.png")

# ── Grafico 32: Top 10 UFs com maior % de alto risco ────────
uf_stats = df_raw.groupby("Unidade da Federação").agg(
    total=("RISCO", "count"),
    alto_risco=("RISCO", "sum")
).assign(pct_alto=lambda x: (x["alto_risco"] / x["total"] * 100).round(1))
uf_stats = uf_stats[uf_stats["total"] >= 100]  # minimo 100 casos para ser representativo
uf_stats = uf_stats.sort_values("pct_alto", ascending=False)

fig, ax = plt.subplots(figsize=(12, 5))
cores_uf = ["#EF9A9A" if v > df_raw["RISCO"].mean()*100 else "#90CAF9"
            for v in uf_stats["pct_alto"]]
ax.bar(uf_stats.index, uf_stats["pct_alto"], color=cores_uf, edgecolor="white")
ax.axhline(df_raw["RISCO"].mean() * 100, color="black", linestyle="--",
           linewidth=1.5, label=f"Media nacional ({df_raw['RISCO'].mean()*100:.1f}%)")
ax.set_title("% de Alto Risco por Estado — PNS 2019\n(vermelho = acima da media nacional)")
ax.set_xlabel("Estado")
ax.set_ylabel("% Alto Risco")
ax.tick_params(axis="x", rotation=45)
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGDIR}/32_risco_por_uf.png")
plt.close()
print(f"\n  Estados com maior % de alto risco (top 5):")
for uf, row in uf_stats.head(5).iterrows():
    print(f"    {uf:<25}: {row['pct_alto']:.1f}% ({row['total']} casos)")
print(f"  ✓ 32_risco_por_uf.png")

# Salvar tabela
uf_stats.to_csv(f"{METDIR}/risco_por_uf.csv")

# ════════════════════════════════════════════════════════════
# ANALISE 2 — PERFIL DO AGRESSOR
# ════════════════════════════════════════════════════════════
print("\n[2/6] Analise do agressor...")

# Agrupar tipos de agressor em categorias
def categorizar_agressor(agressor):
    parceiros = ["Cônjuge/companheiro(a)", "Ex-cônjuge/companheiro(a)", "Namorado(a)/ex"]
    familia   = ["Irmão(ã)", "Filho(a)/enteado(a)", "Pai/mãe/padrasto/madrasta", "Outro parente"]
    conhecidos = ["Amigo/colega/vizinho", "Patrão/chefe", "Empregado(a)"]
    if agressor in parceiros:
        return "Parceiro intimo (atual/ex)"
    elif agressor in familia:
        return "Familiar"
    elif agressor in conhecidos:
        return "Conhecido"
    elif agressor == "Pessoa desconhecida":
        return "Desconhecido"
    elif agressor in ["Não aplicável", "nan"]:
        return None
    else:
        return "Outro"

df_raw["categoria_agressor"] = df_raw["Autor da violência psicológica"].apply(
    lambda x: categorizar_agressor(str(x))
)

df_agressor = df_raw[df_raw["categoria_agressor"].notna()].copy()

agressor_risco = df_agressor.groupby("categoria_agressor").agg(
    total=("RISCO", "count"),
    alto_risco=("RISCO", "sum")
).assign(pct_alto=lambda x: (x["alto_risco"] / x["total"] * 100).round(1))
agressor_risco = agressor_risco.sort_values("pct_alto", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

agressor_risco["total"].sort_values().plot(kind="barh", ax=axes[0],
    color="#90CAF9", edgecolor="white")
axes[0].set_title("Volume de Casos por Tipo de Agressor")
axes[0].set_xlabel("Quantidade de mulheres")

agressor_risco["pct_alto"].sort_values().plot(kind="barh", ax=axes[1],
    color="#EF9A9A", edgecolor="white")
axes[1].axvline(df_agressor["RISCO"].mean() * 100, color="black", linestyle="--",
                linewidth=1.5, label=f"Media geral")
axes[1].set_title("% de Alto Risco por Tipo de Agressor")
axes[1].set_xlabel("% Alto Risco")
axes[1].legend()

plt.suptitle("Perfil do Agressor e Risco de Feminicidio — PNS 2019",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/33_perfil_agressor_risco.png")
plt.close()

print(f"  % de alto risco por tipo de agressor:")
for ag, row in agressor_risco.iterrows():
    print(f"    {ag:<35}: {row['pct_alto']:.1f}% ({row['total']:,} casos)")
print(f"  ✓ 33_perfil_agressor_risco.png")
agressor_risco.to_csv(f"{METDIR}/risco_por_agressor.csv")

# ── Grafico 34: Agressor especifico (top 10 detalhado) ───────
autor_col = "Autor da violência psicológica"
autor_stats = df_raw[df_raw[autor_col] != "Não aplicável"].groupby(autor_col).agg(
    total=("RISCO", "count"),
    alto_risco=("RISCO", "sum")
).assign(pct_alto=lambda x: (x["alto_risco"] / x["total"] * 100).round(1))
autor_stats = autor_stats[autor_stats["total"] >= 50].sort_values("pct_alto", ascending=True)

fig, ax = plt.subplots(figsize=(11, 6))
cores = ["#EF9A9A" if v > df_raw["RISCO"].mean()*100 else "#90CAF9"
         for v in autor_stats["pct_alto"]]
ax.barh(autor_stats.index, autor_stats["pct_alto"], color=cores, edgecolor="white")
ax.axvline(df_raw["RISCO"].mean() * 100, color="black", linestyle="--",
           linewidth=1.5, label=f"Media geral ({df_raw['RISCO'].mean()*100:.1f}%)")
ax.set_title("% de Alto Risco por Autor da Violencia Psicologica\n(vermelho = acima da media)")
ax.set_xlabel("% Alto Risco")
ax.legend()
for bar in ax.patches:
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
            f"{bar.get_width():.1f}%", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/34_agressor_detalhado.png")
plt.close()
print(f"  ✓ 34_agressor_detalhado.png")

# ════════════════════════════════════════════════════════════
# ANALISE 3 — LOCAL DA VIOLENCIA
# ════════════════════════════════════════════════════════════
print("\n[3/6] Analise do local da violencia...")

local_col = "Local da violência psicológica"
local_stats = df_raw[df_raw[local_col] != "Não aplicável"].groupby(local_col).agg(
    total=("RISCO", "count"),
    alto_risco=("RISCO", "sum")
).assign(pct_alto=lambda x: (x["alto_risco"] / x["total"] * 100).round(1))
local_stats = local_stats.sort_values("pct_alto", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

local_stats["total"].sort_values().plot(kind="barh", ax=axes[0],
    color="#90CAF9", edgecolor="white")
axes[0].set_title("Volume de Casos por Local da Violencia")
axes[0].set_xlabel("Quantidade de mulheres")

local_stats["pct_alto"].sort_values().plot(kind="barh", ax=axes[1],
    color="#EF9A9A", edgecolor="white")
axes[1].axvline(df_raw["RISCO"].mean() * 100, color="black", linestyle="--",
                linewidth=1.5, label=f"Media geral ({df_raw['RISCO'].mean()*100:.1f}%)")
axes[1].set_title("% de Alto Risco por Local da Violencia")
axes[1].set_xlabel("% Alto Risco")
axes[1].legend()

plt.suptitle("Local da Violencia e Risco de Feminicidio — PNS 2019",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/35_local_violencia_risco.png")
plt.close()

print(f"  % de alto risco por local:")
for local, row in local_stats.iterrows():
    print(f"    {local:<30}: {row['pct_alto']:.1f}% ({row['total']:,} casos)")
print(f"  ✓ 35_local_violencia_risco.png")
local_stats.to_csv(f"{METDIR}/risco_por_local.csv")

# ════════════════════════════════════════════════════════════
# ANALISE 4 — REGRAS DA ARVORE EM LINGUAGEM HUMANA
# ════════════════════════════════════════════════════════════
print("\n[4/6] Interpretando regras da arvore...")

with open("data/processed/modelo_arvore.pkl", "rb") as f:
    dt = pickle.load(f)

df_clean = pd.read_csv("data/processed/pns_2019_clean.csv")
TARGET = "RISCO_FEMINICIDIO"
X = df_clean.drop(columns=[TARGET])
y = df_clean[TARGET]

# Analisar cada folha da arvore
n_nos     = dt.tree_.node_count
criancas_esq  = dt.tree_.children_left
criancas_dir  = dt.tree_.children_right
features  = dt.tree_.feature
thresholds = dt.tree_.threshold
valores   = dt.tree_.value

folhas = []
for i in range(n_nos):
    if criancas_esq[i] == criancas_dir[i]:  # e folha
        v = valores[i][0]
        total = int(v.sum())
        baixo = int(v[0])
        alto  = int(v[1])
        pct_alto = alto / total * 100 if total > 0 else 0
        folhas.append({
            "no": i,
            "total": total,
            "alto_risco": alto,
            "baixo_risco": baixo,
            "pct_alto": pct_alto,
            "classe": "ALTO RISCO" if pct_alto >= 50 else "BAIXO RISCO"
        })

df_folhas = pd.DataFrame(folhas).sort_values("pct_alto", ascending=False)

# Top 5 folhas de maior risco com mais casos
top_folhas_alto = df_folhas[df_folhas["pct_alto"] >= 70].sort_values("total", ascending=False).head(5)
top_folhas_baixo = df_folhas[df_folhas["pct_alto"] <= 30].sort_values("total", ascending=False).head(5)

# Grafico 36: Distribuicao das folhas por probabilidade
fig, ax = plt.subplots(figsize=(11, 5))
ax.hist(df_folhas["pct_alto"], bins=20, color="#90CAF9", edgecolor="white", alpha=0.8)
ax.axvline(50, color="black", linestyle="--", linewidth=2, label="Limite de decisao (50%)")
ax.axvline(df_folhas["pct_alto"].mean(), color="#EF9A9A", linestyle="--",
           linewidth=2, label=f"Media das folhas ({df_folhas['pct_alto'].mean():.1f}%)")
ax.set_title("Distribuicao das Folhas da Arvore por Probabilidade de Alto Risco")
ax.set_xlabel("% de Alto Risco na folha")
ax.set_ylabel("Numero de folhas")
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGDIR}/36_distribuicao_folhas_arvore.png")
plt.close()
print(f"  Total de folhas: {len(df_folhas)}")
print(f"  Folhas de alto risco (>= 50%): {(df_folhas['pct_alto'] >= 50).sum()}")
print(f"  Folhas de baixo risco (< 50%): {(df_folhas['pct_alto'] < 50).sum()}")
print(f"  ✓ 36_distribuicao_folhas_arvore.png")

# Salvar relatorio de regras em linguagem humana
regras_texto = export_text(dt, feature_names=list(X.columns), max_depth=3)

with open(f"{METDIR}/regras_interpretadas.txt", "w", encoding="utf-8") as f:
    f.write("INTERPRETACAO DAS REGRAS DA ARVORE DE DECISAO\n")
    f.write("=" * 60 + "\n\n")
    f.write("ESTATISTICAS DAS FOLHAS:\n")
    f.write(f"  Total de folhas: {len(df_folhas)}\n")
    f.write(f"  Folhas de alto risco (>= 50%): {(df_folhas['pct_alto'] >= 50).sum()}\n")
    f.write(f"  Folhas de baixo risco (< 50%): {(df_folhas['pct_alto'] < 50).sum()}\n\n")
    f.write("TOP 5 FOLHAS COM MAIOR CONCENTRACAO DE ALTO RISCO:\n")
    for _, row in top_folhas_alto.iterrows():
        f.write(f"  No {int(row['no'])}: {row['pct_alto']:.1f}% alto risco | "
                f"{row['total']} casos | {row['alto_risco']} alto / {row['baixo_risco']} baixo\n")
    f.write("\nTOP 5 FOLHAS COM MAIOR CONCENTRACAO DE BAIXO RISCO:\n")
    for _, row in top_folhas_baixo.iterrows():
        f.write(f"  No {int(row['no'])}: {row['pct_alto']:.1f}% alto risco | "
                f"{row['total']} casos | {row['alto_risco']} alto / {row['baixo_risco']} baixo\n")
    f.write("\n\nREGRAS COMPLETAS (profundidade 3):\n")
    f.write(regras_texto)

print(f"  ✓ Regras interpretadas salvas em outputs/metrics/regras_interpretadas.txt")

# ════════════════════════════════════════════════════════════
# ANALISE 5 — CASOS DISCORDANTES ENTRE OS MODELOS
# ════════════════════════════════════════════════════════════
print("\n[5/6] Analisando casos discordantes...")

with open("data/processed/modelo_knn.pkl", "rb") as f:
    knn = pickle.load(f)

y_pred_dt  = dt.predict(X)
y_pred_knn = knn.predict(X)

df_disc = df_raw.copy().reset_index(drop=True)
df_disc["pred_dt"]  = y_pred_dt
df_disc["pred_knn"] = y_pred_knn
df_disc["real"]     = y.values
df_disc["discordante"] = (df_disc["pred_dt"] != df_disc["pred_knn"]).astype(int)

concordantes  = df_disc[df_disc["discordante"] == 0]
discordantes  = df_disc[df_disc["discordante"] == 1]

print(f"  Concordantes:  {len(concordantes):,} ({len(concordantes)/len(df_disc)*100:.1f}%)")
print(f"  Discordantes:  {len(discordantes):,} ({len(discordantes)/len(df_disc)*100:.1f}%)")

# Perfil dos discordantes vs concordantes
print(f"\n  Comparacao de perfil:")
print(f"  {'Caracteristica':<35} {'Concordantes':>14} {'Discordantes':>14}")
print(f"  {'-'*63}")
print(f"  {'Idade media':<35} {concordantes['Idade'].mean():>13.1f} {discordantes['Idade'].mean():>13.1f}")
pct_parda_c = (concordantes['Cor ou raça'] == 'Parda').mean() * 100
pct_parda_d = (discordantes['Cor ou raça'] == 'Parda').mean() * 100
print(f"  {'% mulheres pardas':<35} {pct_parda_c:>13.1f}% {pct_parda_d:>13.1f}%")
print(f"  {'% real alto risco':<35} {concordantes['real'].mean()*100:>13.1f}% {discordantes['real'].mean()*100:>13.1f}%")
print(f"  {'% urbano':<35} {(concordantes['Área']=='Urbano').mean()*100:>13.1f}% {(discordantes['Área']=='Urbano').mean()*100:>13.1f}%")

# Grafico 37: Quem foi certo nos discordantes
disc_verdade = discordantes.groupby(
    ["real", "pred_dt"]
).size().reset_index(name="casos")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribuicao de idade
discordantes["Idade"].hist(ax=axes[0], bins=20, color="#EF9A9A",
    alpha=0.7, label="Discordantes", density=True)
concordantes["Idade"].hist(ax=axes[0], bins=20, color="#90CAF9",
    alpha=0.5, label="Concordantes", density=True)
axes[0].set_title("Distribuicao de Idade\nConcordantes vs Discordantes")
axes[0].set_xlabel("Idade")
axes[0].set_ylabel("Densidade")
axes[0].legend()

# Quem acertou nos discordantes
acerto_dt  = (discordantes["pred_dt"] == discordantes["real"]).sum()
acerto_knn = (discordantes["pred_knn"] == discordantes["real"]).sum()
ambos_erram = ((discordantes["pred_dt"] != discordantes["real"]) &
               (discordantes["pred_knn"] != discordantes["real"])).sum()

labels_pizza = ["Arvore acertou\nKNN errou", "KNN acertou\nArvore errou", "Ambos erraram"]
valores_pizza = [
    acerto_dt - (len(discordantes) - acerto_dt - acerto_knn + ambos_erram),
    acerto_knn - (len(discordantes) - acerto_dt - acerto_knn + ambos_erram),
    ambos_erram
]
valores_pizza = [max(0, v) for v in valores_pizza]
soma = sum(valores_pizza)
if soma > 0:
    valores_pizza_pct = [v/soma*100 for v in valores_pizza]
    wedges, _, autotexts = axes[1].pie(
        valores_pizza_pct,
        labels=labels_pizza,
        autopct="%1.1f%%",
        colors=["#90CAF9", "#EF9A9A", "#FFE082"],
        startangle=90
    )
axes[1].set_title("Nos 2.175 casos discordantes:\nQual modelo acertou?")

plt.suptitle("Analise dos Casos Discordantes entre Arvore e KNN", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/37_analise_discordantes.png")
plt.close()

print(f"\n  Nos {len(discordantes):,} casos discordantes:")
print(f"    Arvore acertou:  {acerto_dt:,} ({acerto_dt/len(discordantes)*100:.1f}%)")
print(f"    KNN acertou:     {acerto_knn:,} ({acerto_knn/len(discordantes)*100:.1f}%)")
print(f"    Ambos erraram:   {ambos_erram:,} ({ambos_erram/len(discordantes)*100:.1f}%)")
print(f"  ✓ 37_analise_discordantes.png")

# Grafico 38: UF com mais discordancias
uf_disc = discordantes.groupby("Unidade da Federação").size()
uf_total = df_disc.groupby("Unidade da Federação").size()
uf_pct_disc = (uf_disc / uf_total * 100).sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(12, 5))
uf_pct_disc.plot(kind="bar", ax=ax, color="#FFE082", edgecolor="white")
ax.axhline(len(discordantes)/len(df_disc)*100, color="black", linestyle="--",
           linewidth=1.5, label=f"Media nacional ({len(discordantes)/len(df_disc)*100:.1f}%)")
ax.set_title("% de Casos Discordantes por Estado\n(estados com mais casos ambiguos)")
ax.set_xlabel("Estado")
ax.set_ylabel("% Discordante")
ax.tick_params(axis="x", rotation=45)
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGDIR}/38_discordantes_por_uf.png")
plt.close()
print(f"  ✓ 38_discordantes_por_uf.png")

# ════════════════════════════════════════════════════════════
# ANALISE 6 — COMPARACAO PNS 2013 vs 2019
# ════════════════════════════════════════════════════════════
print("\n[6/6] Comparacao PNS 2013 vs 2019...")

# Grafico 39: Distribuicao de idade comparativa
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

df_raw["Idade"].hist(ax=axes[0], bins=20, color="#EF9A9A",
    alpha=0.7, label="PNS 2019 (n=8.753)", density=True)
df_2013["Idade"].hist(ax=axes[0], bins=20, color="#90CAF9",
    alpha=0.7, label="PNS 2013 (n=1.042)", density=True)
axes[0].axvline(df_raw["Idade"].mean(), color="#EF9A9A", linestyle="--",
                linewidth=2, label=f"Media 2019: {df_raw['Idade'].mean():.1f} anos")
axes[0].axvline(df_2013["Idade"].mean(), color="#1565C0", linestyle="--",
                linewidth=2, label=f"Media 2013: {df_2013['Idade'].mean():.1f} anos")
axes[0].set_title("Distribuicao de Idade das Vitimas\nPNS 2013 vs PNS 2019")
axes[0].set_xlabel("Idade")
axes[0].set_ylabel("Densidade")
axes[0].legend(fontsize=8)

# Comparacao de raca/cor
raca_2013 = df_2013["Cor ou raça"].value_counts(normalize=True).mul(100).round(1)
raca_2019 = df_raw["Cor ou raça"].value_counts(normalize=True).mul(100).round(1)

racas_comuns = sorted(set(raca_2013.index) | set(raca_2019.index))
x = np.arange(len(racas_comuns))
width = 0.35

bars1 = axes[1].bar(x - width/2,
    [raca_2013.get(r, 0) for r in racas_comuns],
    width, label="PNS 2013", color="#90CAF9", alpha=0.85, edgecolor="white")
bars2 = axes[1].bar(x + width/2,
    [raca_2019.get(r, 0) for r in racas_comuns],
    width, label="PNS 2019", color="#EF9A9A", alpha=0.85, edgecolor="white")
axes[1].set_title("Distribuicao por Raca/Cor\nPNS 2013 vs PNS 2019 (%)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(racas_comuns, rotation=25, ha="right")
axes[1].set_ylabel("% das entrevistadas")
axes[1].legend()

plt.suptitle("Evolucao do Perfil das Vitimas de Violencia — 2013 vs 2019",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/39_comparacao_2013_2019.png")
plt.close()

# Grafico 40: Comparacao urbano/rural
area_2013 = df_2013["Área"].value_counts(normalize=True).mul(100).round(1)
area_2019 = df_raw["Área"].value_counts(normalize=True).mul(100).round(1)

fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(2)
width = 0.35
ax.bar(x - width/2,
    [area_2013.get("Urbano", 0), area_2013.get("Rural", 0)],
    width, label="PNS 2013", color="#90CAF9", edgecolor="white")
ax.bar(x + width/2,
    [area_2019.get("Urbano", 0), area_2019.get("Rural", 0)],
    width, label="PNS 2019", color="#EF9A9A", edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(["Urbano", "Rural"])
ax.set_title("Distribuicao Urbano vs Rural\nPNS 2013 vs PNS 2019 (%)")
ax.set_ylabel("% das entrevistadas")
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGDIR}/40_urbano_rural_evolucao.png")
plt.close()

print(f"  Idade media 2013: {df_2013['Idade'].mean():.1f} anos")
print(f"  Idade media 2019: {df_raw['Idade'].mean():.1f} anos")
print(f"  % parda 2013: {raca_2013.get('Parda', 0):.1f}% | 2019: {raca_2019.get('Parda', 0):.1f}%")
print(f"  % urbano 2013: {area_2013.get('Urbano', 0):.1f}% | 2019: {area_2019.get('Urbano', 0):.1f}%")
print(f"  ✓ 39_comparacao_2013_2019.png")
print(f"  ✓ 40_urbano_rural_evolucao.png")

# ════════════════════════════════════════════════════════════
# RESUMO FINAL
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("RESUMO — ANALISES COMPLEMENTARES")
print("=" * 60)

print(f"\n  PERFIL DEMOGRAFICO:")
print(f"    Faixa etaria de maior risco: {tabela_idade_pct['Alto Risco'].idxmax()} "
      f"({tabela_idade_pct['Alto Risco'].max():.1f}%)")
print(f"    Raca com maior risco: {raca_pct['Alto Risco'].index[0]} "
      f"({raca_pct['Alto Risco'].iloc[0]:.1f}%)")
print(f"    Area urbana: {area_pct.get('Urbano', 0):.1f}% vs rural: {area_pct.get('Rural', 0):.1f}%")

print(f"\n  AGRESSOR:")
print(f"    Tipo com maior % de alto risco: {agressor_risco.index[0]} "
      f"({agressor_risco['pct_alto'].iloc[0]:.1f}%)")

print(f"\n  LOCAL:")
print(f"    Local com maior % de alto risco: {local_stats.index[0]} "
      f"({local_stats['pct_alto'].iloc[0]:.1f}%)")

print(f"\n  DISCORDANTES:")
print(f"    Total: {len(discordantes):,} casos ({len(discordantes)/len(df_disc)*100:.1f}%)")
print(f"    Arvore acertou: {acerto_dt/len(discordantes)*100:.1f}% dos discordantes")
print(f"    KNN acertou:    {acerto_knn/len(discordantes)*100:.1f}% dos discordantes")

print(f"\n  EVOLUCAO 2013 -> 2019:")
print(f"    Idade media: {df_2013['Idade'].mean():.1f} -> {df_raw['Idade'].mean():.1f} anos")
print(f"    % parda:     {raca_2013.get('Parda', 0):.1f}% -> {raca_2019.get('Parda', 0):.1f}%")
print(f"    % urbana:    {area_2013.get('Urbano', 0):.1f}% -> {area_2019.get('Urbano', 0):.1f}%")

print(f"\n  GRAFICOS GERADOS (29 a 40):")
graficos_novos = [
    ("29_perfil_idade_risco.png", "Distribuicao de risco por faixa etaria"),
    ("30_perfil_raca_risco.png", "% de alto risco por raca/cor"),
    ("31_perfil_area_risco.png", "Risco urbano vs rural"),
    ("32_risco_por_uf.png", "% de alto risco por estado"),
    ("33_perfil_agressor_risco.png", "Risco por categoria de agressor"),
    ("34_agressor_detalhado.png", "Risco por autor especifico da violencia"),
    ("35_local_violencia_risco.png", "Risco por local da violencia"),
    ("36_distribuicao_folhas_arvore.png", "Distribuicao das folhas por probabilidade"),
    ("37_analise_discordantes.png", "Quem acertou nos casos discordantes"),
    ("38_discordantes_por_uf.png", "Estados com mais casos ambiguos"),
    ("39_comparacao_2013_2019.png", "Perfil demografico 2013 vs 2019"),
    ("40_urbano_rural_evolucao.png", "Evolucao urbano/rural entre as pesquisas"),
]
for fname, desc in graficos_novos:
    print(f"  ✓ {fname:<45} {desc}")

print(f"\n  ARQUIVOS DE METRICAS:")
print(f"  ✓ outputs/metrics/risco_por_uf.csv")
print(f"  ✓ outputs/metrics/risco_por_agressor.csv")
print(f"  ✓ outputs/metrics/risco_por_local.csv")
print(f"  ✓ outputs/metrics/regras_interpretadas.txt")

print(f"\n✅ Analises complementares concluidas!")
print(f"   Total de graficos do projeto: 40")