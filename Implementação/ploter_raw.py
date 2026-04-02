import matplotlib.pyplot as plt
import pandas as pd
import os

diretorio_arquivos = r'../Arquivos'

arquivos = [f'conjunto{i}.txt' for i in range(1, 7)]

for arquivo in arquivos:
    caminho_arquivo = os.path.join(diretorio_arquivos, arquivo)
    
    if os.path.exists(caminho_arquivo):
        try:
            dados = pd.read_csv(caminho_arquivo, header=None)
            
            y = dados.iloc[:, 0]
            x = dados.iloc[:, 1]
            
            plt.figure(figsize=(10, 6))
            plt.plot(x, y, label=f'Dados de {arquivo}')
            plt.title(f'Gráfico do {arquivo}')
            plt.xlabel('Eixo X (Coluna 2)')
            plt.ylabel('Eixo Y (Coluna 1)')
            plt.grid(True)
            plt.legend()
            
            plt.show()
            
        except Exception as e:
            print(f"Erro ao processar {arquivo}: {e}")
    else:
        print(f"Arquivo {arquivo} não encontrado em {diretorio_arquivos}")
