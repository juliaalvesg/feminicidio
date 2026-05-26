"""
02_limpeza.py
Limpeza e Pré-processamento dos Dados
Projeto: Fatores de risco para feminicídio no Brasil
Disciplina: Ciência de Dados — Dom Helder Centro Universitário

Base principal: PNS 2019 (Pesquisa Nacional de Saúde)

Variável alvo: RISCO_FEMINICIDIO (composta)
  Alto risco (1) se a mulher sofreu QUALQUER UM destes indicadores letais:
    - Agressão física com arma (faca, arma de fogo)
    - Agressão física: estrangular/asfixiar/queimar
    - Ameaça contra pessoa importante (12 meses)
    - Violência sexual na vida: ameaça/forçar ato sexual

  Fundamentação: Campbell et al. (2003) — Danger Assessment Scale.
  Esses são os fatores associados diretamente ao risco de morte por parceiro íntimo.

  Nota metodológica: a série histórica (feminicidio_serie_historica.csv) contém
  apenas óbitos confirmados, sem grupo de controle (não mortes). Por isso, ela é
  usada para contextualização histórica e geográfica na Introdução do artigo.
  O modelo de classificação é construído sobre a PNS 2019, que possui tanto mulheres
  em situação de risco quanto mulheres sem registro de violência, permitindo a
  construção do problema de classificação binária.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
import os
import pickle

os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs/metrics", exist_ok=True)

print("=" * 60)
print("FASE 2 — LIMPEZA E PRÉ-PROCESSAMENTO")
print("=" * 60)

# ════════════════════════════════════════════════════════════
# 1. CARREGAMENTO
# ════════════════════════════════════════════════════════════
print("\n[1/8] Carregando PNS 2019...")
df = pd.read_csv("data/raw/pns_violencia_fem_2019.csv", encoding="utf-8")
print(f"  Shape original: {df.shape[0]:,} linhas x {df.shape[1]} colunas")

# Salvar cópia da base bruta (entregável do artigo)
df.to_csv("data/processed/pns_2019_raw_copy.csv", index=False)

# ════════════════════════════════════════════════════════════
# 2. REMOÇÃO DAS COLUNAS DEFINIDAS PELA EQUIPE
# ════════════════════════════════════════════════════════════
print("\n[2/8] Removendo colunas com dados insuficientes...")

COLUNAS_REMOVER = [
    "Frequência da violência sexual",
    "DST ou gravidez por ato sexual forçado",
    "Internação por 24h ou mais",
    "Local da violência sexual",
    "Recebeu atendimento de saúde",
    "Local do atendimento de saúde",
]

existem = [c for c in COLUNAS_REMOVER if c in df.columns]
df = df.drop(columns=existem)
print(f"  Removidas: {len(existem)} colunas")
for c in existem:
    print(f"    - {c}")
print(f"  Shape após remoção: {df.shape}")

# ════════════════════════════════════════════════════════════
# 3. CONSTRUÇÃO DA VARIÁVEL ALVO COMPOSTA
# ════════════════════════════════════════════════════════════
print("\n[3/8] Construindo variável alvo composta (RISCO_FEMINICIDIO)...")

# Indicadores de risco letal baseados na literatura científica
# Referência: Campbell et al. (2003) — Danger Assessment Scale
INDICADORES_RISCO_LETAL = {
    "Agressão física com arma (faca, arma de fogo)": "Sim",
    "Agressão física: estrangular/asfixiar/queimar": "Sim",
    "Ameaça contra pessoa importante (12 meses)": "Sim",
    "Violência sexual na vida: ameaça/forçar ato sexual": "Sim",
}

# Verificar que todas as colunas existem
for col in INDICADORES_RISCO_LETAL:
    assert col in df.columns, f"Coluna não encontrada: {col}"

# Alto risco = sofreu QUALQUER um dos indicadores letais
condicao_risco = pd.Series(False, index=df.index)
for col, valor in INDICADORES_RISCO_LETAL.items():
    condicao_risco = condicao_risco | (df[col] == valor)

TARGET = "RISCO_FEMINICIDIO"
df[TARGET] = condicao_risco.astype(int)

alto_risco = df[TARGET].sum()
baixo_risco = (df[TARGET] == 0).sum()
total = len(df)

print(f"\n  Indicadores de risco letal utilizados:")
for col, val in INDICADORES_RISCO_LETAL.items():
    n = (df[col] == val).sum()
    print(f"    [{n:>4} casos] {col}")

print(f"\n  Distribuição da variável alvo:")
print(f"    Alto risco  (1): {alto_risco:,} mulheres ({alto_risco/total*100:.1f}%)")
print(f"    Baixo risco (0): {baixo_risco:,} mulheres ({baixo_risco/total*100:.1f}%)")
print(f"    Balanceamento: {alto_risco/total*100:.1f}% / {baixo_risco/total*100:.1f}%")

# ════════════════════════════════════════════════════════════
# 4. REMOÇÃO DAS COLUNAS QUE COMPÕEM O TARGET
#    (evitar data leakage — o modelo não pode ver as respostas
#     que foram usadas para construir o que ele vai prever)
# ════════════════════════════════════════════════════════════
print("\n[4/8] Removendo colunas que compõem o target (prevenção de data leakage)...")

COLUNAS_TARGET_COMPONENTES = list(INDICADORES_RISCO_LETAL.keys())
df = df.drop(columns=COLUNAS_TARGET_COMPONENTES)
print(f"  Removidas: {len(COLUNAS_TARGET_COMPONENTES)} colunas")
for c in COLUNAS_TARGET_COMPONENTES:
    print(f"    - {c}")
print(f"  Shape após remoção: {df.shape}")

# ════════════════════════════════════════════════════════════
# 5. TRATAMENTO DE "NÃO APLICÁVEL"
# ════════════════════════════════════════════════════════════
print("\n[5/8] Tratando valores 'Não aplicável'...")

# "Não aplicável" significa que a pergunta não se aplica à entrevistada
# (ex: quem não sofreu agressão física não tem frequência de agressão)
# Estratégia: substituir por "Não" — representa ausência do evento

NAO_APLIC = "Não aplicável"
total_substituidos = 0

for col in df.select_dtypes(include="object").columns:
    if col == TARGET:
        continue
    n = (df[col] == NAO_APLIC).sum()
    if n > 0:
        df[col] = df[col].replace(NAO_APLIC, "Não")
        total_substituidos += n

print(f"  Total de 'Não aplicável' substituídos por 'Não': {total_substituidos:,}")

# Verificar nulos remanescentes
nulos = df.isnull().sum().sum()
print(f"  Nulos remanescentes: {nulos}")

# ════════════════════════════════════════════════════════════
# 6. ENCODING DAS VARIÁVEIS CATEGÓRICAS
# ════════════════════════════════════════════════════════════
print("\n[6/8] Encoding de variáveis categóricas (One-Hot)...")

X = df.drop(columns=[TARGET])
y = df[TARGET]

cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = X.select_dtypes(include="number").columns.tolist()

print(f"  Categóricas:  {len(cat_cols)} colunas")
print(f"  Numéricas:    {len(num_cols)} colunas → {num_cols}")

X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=False, dtype=int)
print(f"  Shape após encoding: {X_encoded.shape}")

# ════════════════════════════════════════════════════════════
# 7. NORMALIZAÇÃO DA VARIÁVEL NUMÉRICA (IDADE)
# ════════════════════════════════════════════════════════════
print("\n[7/8] Normalizando Idade (MinMaxScaler)...")

scaler = MinMaxScaler()
X_encoded[num_cols] = scaler.fit_transform(X_encoded[num_cols])

with open("data/processed/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print(f"  Scaler salvo em data/processed/scaler.pkl")
print(f"  Idade normalizada para [0, 1]")

# ════════════════════════════════════════════════════════════
# 8. BALANCEAMENTO COM SMOTE
# ════════════════════════════════════════════════════════════
print("\n[8/8] Balanceamento com SMOTE...")
print(f"  Antes:  {y.value_counts().to_dict()}")
print(f"  Razão atual: {alto_risco/total*100:.1f}% positivo")
print(f"  (balanceamento próximo de 50/50 — SMOTE leve)")

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_encoded, y)

print(f"  Depois: {pd.Series(y_res).value_counts().to_dict()}")
print(f"  Shape final (SMOTE): {X_res.shape}")

# ── Salvar todas as bases ────────────────────────────────────
# Base limpa sem SMOTE (avaliação final com dados reais)
df_clean = X_encoded.copy()
df_clean[TARGET] = y.values
df_clean.to_csv("data/processed/pns_2019_clean.csv", index=False)

# Base com SMOTE (treino dos modelos)
df_smote = pd.DataFrame(X_res, columns=X_encoded.columns)
df_smote[TARGET] = y_res
df_smote.to_csv("data/processed/pns_2019_smote.csv", index=False)

# Lista de features para uso nos modelos
feature_names = X_encoded.columns.tolist()
with open("data/processed/feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)

# ── Resumo para o artigo ─────────────────────────────────────
resumo = pd.DataFrame({
    "Etapa": [
        "Base original",
        "Remoção de colunas (equipe)",
        "Construção do target composto",
        "Remoção das colunas do target (anti-leakage)",
        "Tratamento Não Aplicável",
        "Encoding One-Hot",
        "Normalização MinMax",
        "Balanceamento SMOTE",
    ],
    "Registros": [
        9753, 9753, 9753, 9753, 9753, 9753, 9753,
        int(pd.Series(y_res).shape[0])
    ],
    "Colunas": [
        36, 30, 30,
        30 - len(COLUNAS_TARGET_COMPONENTES),
        30 - len(COLUNAS_TARGET_COMPONENTES),
        len(feature_names) + 1,
        len(feature_names) + 1,
        len(feature_names) + 1,
    ],
    "Observação": [
        "Dados brutos PNS 2019",
        f"Removidas {len(existem)} colunas com dados insuficientes",
        f"Alto risco: {alto_risco} | Baixo risco: {baixo_risco}",
        "4 colunas removidas para evitar data leakage",
        f"{total_substituidos:,} valores substituídos por 'Não'",
        f"{len(cat_cols)} variáveis categóricas → binárias",
        "Idade normalizada para [0, 1]",
        f"Balanceamento 50/50 aplicado no treino",
    ]
})
resumo.to_csv("outputs/metrics/resumo_preprocessamento.csv", index=False)

print("\n" + "=" * 60)
print("RESUMO DO PRÉ-PROCESSAMENTO")
print("=" * 60)
print(f"  Variável alvo:          RISCO_FEMINICIDIO")
print(f"    0 = Baixo risco:      {baixo_risco:,} mulheres ({baixo_risco/total*100:.1f}%)")
print(f"    1 = Alto risco:       {alto_risco:,} mulheres ({alto_risco/total*100:.1f}%)")
print(f"  Features finais:        {len(feature_names)}")
print(f"  Base limpa (real):      {df_clean.shape[0]:,} x {df_clean.shape[1]}")
print(f"  Base SMOTE (treino):    {df_smote.shape[0]:,} x {df_smote.shape[1]}")
print(f"\n  Bases salvas em data/processed/")
print(f"  Execute: python src/03_arvore_decisao.py")