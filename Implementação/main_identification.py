import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

from mollenkamp import mollenkamp
from hagglund import Hagglund
from smith1 import Smith1
from smith2 import smith2
from sundaresan_krishnaswamy import Sundaresan_Krishnaswamy
from zn import identify_zn


def fmt(x):
    return f"{x:.4f}"


def obter_parametros_iniciais(y):
    y0 = y[0]
    yf = np.mean(y[-10:])
    Kp = yf - y0
    return y0, yf, Kp


def fopdt_response(t, K, tau, teta, y0):
    y = np.full_like(t, y0)
    t_start = t[0] + max(0, teta)
    mask = t >= t_start
    y[mask] = y0 + K * (1 - np.exp(-(t[mask] - t_start) / tau))
    return y


def sopdt_response(t, K, zeta, wn, teta, y0):
    y = np.full_like(t, y0)
    t_start = t[0] + max(0, teta)
    mask = t >= t_start
    t_calc = t[mask] - t_start
    if zeta < 1:
        beta = np.sqrt(1 - zeta**2)
        phi = np.arctan(beta / zeta)
        y[mask] = y0 + K * (1 - (1/beta) * np.exp(-zeta * wn * t_calc) * np.sin(wn * beta * t_calc + phi))
    else:
        tau1 = (zeta + np.sqrt(zeta**2 - 1)) / wn
        tau2 = (zeta - np.sqrt(zeta**2 - 1)) / wn
        if abs(tau1 - tau2) < 1e-4:
            y[mask] = y0 + K * (1 - (1 + wn * t_calc) * np.exp(-wn * t_calc))
        else:
            y[mask] = y0 + K * (1 - (tau1 * np.exp(-t_calc / tau1) - tau2 * np.exp(-t_calc / tau2)) / (tau1 - tau2))
    return y


def smith2_response(t, K, zeta, tau, teta, y0):
    y = np.full_like(t, y0)
    t_start = t[0] + max(0, teta)
    mask = t >= t_start
    t_calc = t[mask] - t_start
    if zeta < 1:
        wn = 1 / tau
        beta = np.sqrt(1 - zeta**2)
        phi = np.arctan(beta / zeta)
        y[mask] = y0 + K * (1 - (1/beta) * np.exp(-zeta * wn * t_calc) * np.sin(wn * beta * t_calc + phi))
    else:
        term = np.sqrt(zeta**2 - 1)
        tau1 = tau * (zeta + term)
        tau2 = tau * (zeta - term)
        y[mask] = y0 + K * (1 - (tau1 * np.exp(-t_calc/tau1) - tau2 * np.exp(-t_calc/tau2))/(tau1 - tau2))
    return y


def processar_conjunto(file_path):
    print(f"Processando: {os.path.basename(file_path)}")
    try:
        dados = pd.read_csv(file_path, header=None)
        y_raw = dados.iloc[:, 0].values
        t = dados.iloc[:, 1].values

        y0, yf, Kp = obter_parametros_iniciais(y_raw)

        invertido = Kp < 0

        y_proc = -y_raw if invertido else y_raw.copy()

        y0_proc = y_proc[0]
        y_filt = savgol_filter(y_proc, 11, 2)

        metodos = {
            "Ziegler-Nichols": identify_zn,
            "Hagglund": Hagglund,
            "Smith 1a": Smith1,
            "Sundaresan-Krishnaswamy": Sundaresan_Krishnaswamy,
            "Smith 2a": smith2,
            "Mollenkamp": mollenkamp
        }

        resultados = {}
        tabela_dados = []

        for nome, func in metodos.items():
            try:
                if nome == "Mollenkamp":
                    K, zeta, wn, teta = func(y_proc, t)
                    K_final = -K if invertido else K
                    y_sim = sopdt_response(t, K, zeta, wn, teta, y0_proc)
                    if invertido:
                        y_sim = -y_sim
                    params = f"K={fmt(K_final)}, ζ={fmt(zeta)}, ωn={fmt(wn)}, θ={fmt(teta)}"

                elif nome == "Smith 2a":
                    K, zeta, tau, teta = func(y_proc, t)
                    K_final = -K if invertido else K
                    y_sim = smith2_response(t, K, zeta, tau, teta, y0_proc)
                    if invertido:
                        y_sim = -y_sim
                    params = f"K={fmt(K_final)}, ζ={fmt(zeta)}, τ={fmt(tau)}, θ={fmt(teta)}"

                else:
                    K, tau, teta = func(y_proc, t)
                    K_final = -K if invertido else K
                    y_sim = fopdt_response(t, K, tau, teta, y0_proc)
                    if invertido:
                        y_sim = -y_sim
                    params = f"K={fmt(K_final)}, τ={fmt(tau)}, θ={fmt(teta)}"

                resultados[nome] = y_sim
                tabela_dados.append([nome, params])

            except Exception as e:
                print(f"  Erro no método {nome}: {e}")

        y_filt_plot = -y_filt if invertido else y_filt

        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.4])

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, :])

        ax1.plot(t, y_raw, label='Bruto', alpha=0.3)
        ax1.plot(t, y_filt_plot, label='Filtrado')
        ax1.set_title('Tratamento de Sinal')
        ax1.legend()
        ax1.grid(True)

        ax2.plot(t, y_filt_plot, label='Original (Filt)', linewidth=2)
        for nome, y_sim in resultados.items():
            ax2.plot(t, y_sim, label=nome, linestyle='--')
        ax2.set_title('Comparativo de Modelos')
        ax2.legend(loc='upper right', fontsize='small', ncol=2)
        ax2.grid(True)

        ax3.axis('off')
        col_labels = ['Método de Identificação', 'Parâmetros Calculados']
        tabela = ax3.table(cellText=tabela_dados, colLabels=col_labels, loc='center', cellLoc='left')
        tabela.auto_set_font_size(False)
        tabela.set_fontsize(10)
        tabela.scale(1, 2)

        plt.suptitle(f'Identificação de Processo: {os.path.basename(file_path)}', fontsize=16)
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"Erro ao processar arquivo: {e}")

if __name__ == "__main__":
    diretorio_dados = r'../Arquivos'
    if not os.path.exists(diretorio_dados):
        print(f"Diretório {diretorio_dados} não encontrado.")
    else:
        arquivos = [f for f in os.listdir(diretorio_dados) if f.startswith('conjunto') and f.endswith('.txt')]
        try:
            arquivos.sort(key=lambda x: int(''.join(filter(str.isdigit, x))))
        except:
            arquivos.sort()

        if not arquivos:
            print("Nenhum arquivo compatível encontrado.")
        else:
            for arquivo in arquivos:
                caminho = os.path.join(diretorio_dados, arquivo)
                processar_conjunto(caminho)