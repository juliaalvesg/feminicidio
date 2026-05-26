import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})
FIGDIR = "outputs/figures"
os.makedirs(FIGDIR, exist_ok=True)

print("=" * 60)
print("FASE 1 — ANÁLISE EXPLORATÓRIA DE DADOS")
print("=" * 60)

# ════════════════════════════════════════════════════════════
# 1. SÉRIE HISTÓRICA DE FEMINICÍDIO (óbitos reais)
# ════════════════════════════════════════════════════════════
print("\n[1/4] Carregando série histórica de feminicídio...")
df_hist = pd.read_csv(
    "data/raw/feminicidio_serie_historica.csv",
    encoding="utf-8",
    low_memory=False
)
print(f"  Shape: {df_hist.shape[0]:,} linhas x {df_hist.shape[1]} colunas")

# Converter datas
df_hist["DT_OBITO"] = pd.to_datetime(df_hist["DT_OBITO"].astype(str), format="%d%m%Y", errors="coerce")
df_hist["ANO"] = df_hist["DT_OBITO"].dt.year

# Filtrar apenas homicídios (feminicídios confirmados)
df_fem = df_hist[df_hist["TIPO_OBITO"] == "HOMICIDIO"].copy()
print(f"  Homicídios femininos: {len(df_fem):,} ({len(df_fem)/len(df_hist)*100:.1f}%)")

# ── Gráfico 1: Evolução anual de feminicídios ────────────────
serie_anual = df_fem.groupby("ANO").size().reset_index(name="casos")
serie_anual = serie_anual[(serie_anual["ANO"] >= 2000) & (serie_anual["ANO"] <= 2023)]

fig, ax = plt.subplots(figsize=(12, 5))
ax.fill_between(serie_anual["ANO"], serie_anual["casos"], alpha=0.3, color="firebrick")
ax.plot(serie_anual["ANO"], serie_anual["casos"], marker="o", color="firebrick", linewidth=2)
ax.set_title("Evolução Anual de Feminicídios no Brasil (2000–2023)")
ax.set_xlabel("Ano")
ax.set_ylabel("Número de casos")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
plt.savefig(f"{FIGDIR}/01_evolucao_anual.png")
plt.close()
print(f"  ✓ Gráfico salvo: 01_evolucao_anual.png")

# ── Gráfico 2: Distribuição por raça/cor ────────────────────
raca = df_fem["RACA_COR"].value_counts()
fig, ax = plt.subplots(figsize=(8, 4))
raca.plot(kind="bar", ax=ax, color=sns.color_palette("muted"), edgecolor="white")
ax.set_title("Feminicídios por Raça/Cor")
ax.set_xlabel("Raça/Cor")
ax.set_ylabel("Casos")
ax.tick_params(axis='x', rotation=30)
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/02_raca_cor.png")
plt.close()
print(f"  ✓ Gráfico salvo: 02_raca_cor.png")

# ── Gráfico 3: Distribuição por estado civil ────────────────
estcivil = df_fem["EST_CIVIL"].value_counts()
fig, ax = plt.subplots(figsize=(8, 4))
estcivil.plot(kind="bar", ax=ax, color=sns.color_palette("Set2"), edgecolor="white")
ax.set_title("Feminicídios por Estado Civil")
ax.set_xlabel("Estado Civil")
ax.set_ylabel("Casos")
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/03_estado_civil.png")
plt.close()
print(f"  ✓ Gráfico salvo: 03_estado_civil.png")

# ── Gráfico 4: Local de ocorrência ──────────────────────────
local = df_fem["LOCAL_OCORRENCIA_OBITO"].value_counts()
fig, ax = plt.subplots(figsize=(8, 4))
local.plot(kind="bar", ax=ax, color=sns.color_palette("coolwarm"), edgecolor="white")
ax.set_title("Feminicídios por Local de Ocorrência")
ax.set_xlabel("Local")
ax.set_ylabel("Casos")
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/04_local_ocorrencia.png")
plt.close()
print(f"  ✓ Gráfico salvo: 04_local_ocorrencia.png")

# ── Gráfico 5: Meios (descrição do óbito) ───────────────────
meios = df_fem["DESCRICAO"].value_counts().head(10)
fig, ax = plt.subplots(figsize=(10, 5))
meios.sort_values().plot(kind="barh", ax=ax, color="steelblue", edgecolor="white")
ax.set_title("Top 10 Meios de Feminicídio")
ax.set_xlabel("Casos")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/05_meios_feminicidio.png")
plt.close()
print(f"  ✓ Gráfico salvo: 05_meios_feminicidio.png")

# ════════════════════════════════════════════════════════════
# 2. ANÁLISE GEOGRÁFICA (join com geo)
# ════════════════════════════════════════════════════════════
print("\n[2/4] Análise geográfica...")
df_geo = pd.read_csv("data/raw/geo_macroregiao.csv", encoding="utf-8")

# Join: série histórica + geo por código de município
df_geo_join = df_geo[["MUNCOD", "sg_uf", "uf", "regiao_pais", "populacao_ibge_2022"]].copy()
df_geo_join = df_geo_join.rename(columns={"MUNCOD": "COD_MUNICIPIO_OBITO"})
df_geo_merge = df_fem.merge(df_geo_join, on="COD_MUNICIPIO_OBITO", how="left")

casos_uf = df_geo_merge.groupby("sg_uf").size().sort_values(ascending=False).reset_index(name="casos")

# Gráfico 6: Casos por UF
fig, ax = plt.subplots(figsize=(14, 5))
sns.barplot(data=casos_uf, x="sg_uf", y="casos", ax=ax,
            palette="Reds_r", order=casos_uf["sg_uf"])
ax.set_title("Total de Feminicídios por Estado (UF)")
ax.set_xlabel("Estado")
ax.set_ylabel("Casos")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/06_casos_por_uf.png")
plt.close()
print(f"  ✓ Gráfico salvo: 06_casos_por_uf.png")

# Gráfico 7: Taxa por região
casos_regiao = df_geo_merge.groupby("regiao_pais").size().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4))
casos_regiao.plot(kind="bar", ax=ax, color=sns.color_palette("Spectral"), edgecolor="white")
ax.set_title("Feminicídios por Região do Brasil")
ax.set_xlabel("Região")
ax.set_ylabel("Total de casos")
ax.tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/07_casos_por_regiao.png")
plt.close()
print(f"  ✓ Gráfico salvo: 07_casos_por_regiao.png")

# ════════════════════════════════════════════════════════════
# 3. PNS 2019 — BASE PRINCIPAL DO MODELO ML
# ════════════════════════════════════════════════════════════
print("\n[3/4] Análise da PNS 2019 (base do modelo)...")
df_pns = pd.read_csv("data/raw/pns_violencia_fem_2019.csv", encoding="utf-8")
print(f"  Shape: {df_pns.shape[0]:,} linhas x {df_pns.shape[1]} colunas")

# Variável alvo
df_pns["RISCO_FEMINICIDIO"] = (
    (df_pns["Agressão física com arma (faca, arma de fogo)"] == "Sim") |
    (df_pns["Agressão física: estrangular/asfixiar/queimar"] == "Sim") |
    (df_pns["Ameaça contra pessoa importante (12 meses)"] == "Sim") |
    (df_pns["Violência sexual na vida: ameaça/forçar ato sexual"] == "Sim")
).astype(int)
target_dist = df_pns["RISCO_FEMINICIDIO"].value_counts()
target_dist.index = ["Baixo Risco", "Alto Risco"]
print(f"\n  Distribuição da variável alvo (RISCO_FEMINICIDIO composto):")
print(f"  {target_dist.to_dict()}")
print(f"  Balanceamento: {target_dist['Sim']/len(df_pns)*100:.1f}% positivo")

# Gráfico 8: Distribuição da variável alvo
fig, ax = plt.subplots(figsize=(6, 4))
cores = ["#2196F3", "#F44336"]
target_dist.plot(kind="bar", ax=ax, color=cores, edgecolor="white", width=0.5)
ax.set_title("Distribuição da Variável Alvo\n(Agressão Física com Arma)")
ax.set_xlabel("")
ax.set_ylabel("Quantidade de mulheres")
ax.tick_params(axis='x', rotation=0)
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f'{int(bar.get_height()):,}', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig(f"{FIGDIR}/08_distribuicao_alvo.png")
plt.close()
print(f"  ✓ Gráfico salvo: 08_distribuicao_alvo.png")

# Gráfico 9: Idade das vítimas (por grupo de risco)
fig, ax = plt.subplots(figsize=(10, 4))
df_pns[df_pns[target_col] == "Sim"]["Idade"].hist(
    ax=ax, bins=20, color="firebrick", alpha=0.7, label="Com arma (alto risco)"
)
df_pns[df_pns[target_col] == "Não"]["Idade"].hist(
    ax=ax, bins=20, color="steelblue", alpha=0.5, label="Sem arma"
)
ax.set_title("Distribuição de Idade por Nível de Risco")
ax.set_xlabel("Idade")
ax.set_ylabel("Frequência")
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGDIR}/09_idade_por_risco.png")
plt.close()
print(f"  ✓ Gráfico salvo: 09_idade_por_risco.png")

# Gráfico 10: Raça/cor no PNS 2019
fig, ax = plt.subplots(figsize=(8, 4))
df_pns["Cor ou raça"].value_counts().plot(kind="bar", ax=ax,
    color=sns.color_palette("muted"), edgecolor="white")
ax.set_title("Distribuição por Cor/Raça — PNS 2019")
ax.set_xlabel("Cor ou Raça")
ax.set_ylabel("Quantidade")
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/10_raca_pns2019.png")
plt.close()
print(f"  ✓ Gráfico salvo: 10_raca_pns2019.png")

# ════════════════════════════════════════════════════════════
# 4. PNS 2013 vs 2019 — ANÁLISE TEMPORAL
# ════════════════════════════════════════════════════════════
print("\n[4/4] Comparação PNS 2013 vs 2019...")
df_2013 = pd.read_csv("data/raw/pns_violencia_fem_2013.csv", encoding="utf-8")

# Colunas comparáveis entre os dois anos
col_2013 = "Tipo de violência"
col_2019_psico = "Ofensa/humilhação em público (12 meses)"

print(f"  PNS 2013 — Tipo de violência:")
print(f"  {df_2013[col_2013].value_counts().to_dict()}")

# Gráfico 11: Tipo de violência 2013
fig, ax = plt.subplots(figsize=(8, 4))
df_2013[col_2013].value_counts().plot(kind="bar", ax=ax,
    color=sns.color_palette("Set1"), edgecolor="white")
ax.set_title("Tipo de Violência Sofrida — PNS 2013")
ax.set_xlabel("Tipo")
ax.set_ylabel("Casos")
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/11_tipo_violencia_2013.png")
plt.close()
print(f"  ✓ Gráfico salvo: 11_tipo_violencia_2013.png")

# ── Estatísticas descritivas finais ─────────────────────────
print("\n" + "=" * 60)
print("RESUMO ESTATÍSTICO — PNS 2019")
print("=" * 60)
print(df_pns.describe(include="all").T[["count", "unique", "top", "freq"]].to_string())

print("\n✅ Exploração concluída. Gráficos salvos em outputs/figures/")
print("   Execute: python src/02_limpeza.py")