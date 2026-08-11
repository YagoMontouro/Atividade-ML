import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

np.random.seed(42)
dados = pd.DataFrame({
 "horas_estudo": np.random.randint(1, 6, 50),
 "exercicios": np.random.randint(10, 100, 50),
 "frequencia": np.random.randint(60, 100, 50),
 "participacao": np.random.randint(1, 10, 50),
})

dados["nota_anterior"] = dados["horas_estudo"] * 1.5 + np.random.normal(0, 1, 50)
# TESTE 1: Visualizando a estrutura dos dados
print("=== TESTE 1: BASE DE DADOS INICIAL ===")
print(dados.head())
print("-" * 40)

# TESTE 2: Calculando a correlação de Pearson
print("\n=== TESTE 2: MATRIZ DE CORRELAÇÃO ===")
matriz_corr = dados.corr()
print(matriz_corr.round(2))
print("-" * 40)
# Removendo variável colinear
dados_processados = dados.drop(columns=["horas_estudo"])
# TESTE 3: Confirmando a remoção
print("\n=== TESTE 3: COLUNAS APÓS TRATAMENTO ===")
print("Colunas mantidas:", list(dados_processados.columns))
print("-" * 40)
# Criando o índice combinado (Mantenha na mesma linha)
dados_processados["engajamento_total"] = dados_processados["frequencia"] + dados_processados["participacao"]
# TESTE 4: Verificando a nova feature criada
print("\n=== TESTE 4: NOVA FEATURE SINTETIZADA ===")
print(dados_processados[['frequencia', 'participacao', 'engajamento_total']].head())
print("-" * 40)
# Padronização estatística (z-score)
scaler = StandardScaler()
dados_padronizados = scaler.fit_transform(dados_processados)
# Aplicação do PCA para reduzir os dados para apenas 2 componentes
pca = PCA(n_components=2)
dados_pca = pca.fit_transform(dados_padronizados)
# TESTE 5: Análise da variância retida
print("\n=== TESTE 5: RESULTADOS DO PCA ===")
print(f"Variância explicada pelo Comp 1: {pca.explained_variance_ratio_[0]*100:.2f}%")
print(f"Variância explicada pelo Comp 2: {pca.explained_variance_ratio_[1]*100:.2f}%")
variancia_total = sum(pca.explained_variance_ratio_) * 100
print(f"Total de informação retida: {variancia_total:.2f}%")
print("-" * 40)