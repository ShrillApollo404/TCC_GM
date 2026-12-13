#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Estimativa do tempo de recuperação a partir da separação entre pulsos.

Lê arquivos CSV exportados por osciloscópio Siglent, nos quais a base
de tempo encontra-se na coluna 4 (índice 3) e o sinal do canal CH1 na
coluna 5 (índice 4). Detecta os picos consecutivos em CH1 e determina a
menor diferença temporal entre eventos adjacentes como estimativa do
tempo de recuperação do contador Geiger-Müller.

Projeto: Desenvolvimento e caracterização de um contador Geiger-Müller de baixo custo baseado no tubo Geiger M4011 integrado ao Arduino Nano
Instituição: Instituto de Física, Universidade Federal de Uberlândia (UFU)
Autor: Willi Kendrick Dias Acacio
Orientador: Prof. Dr. Mauricio Foschini
Data: 2026-11-21
Versão: 1.0.0

Uso:
    python3 analise_tempo_recuperacao.py SDS00115.CSV
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

# Parâmetros experimentais (definidos manualmente a partir de observações)
ALTURA_MINIMA_PICO_V = 3.0          # só aceita picos acima deste valor
DISTANCIA_MINIMA_PICOS_S = 2e-6     # evita dois picos no mesmo pulso
COLUNA_TEMPO = 3                    # índice da coluna de tempo no CSV
COLUNA_CH1 = 4                      # índice da coluna do canal CH1 no CSV
NUM_MENORES_SEPARACOES = 5          # quantidade de menores separações exibidas


def ler_csv_osciloscopio(caminho: Path) -> pd.DataFrame:
    """Lê tempo e CH1 do CSV, ignorando linhas de cabeçalho ou inválidas."""
    amostras = []
    with open(caminho, "r") as arquivo:
        for linha in arquivo:
            partes = linha.split(",")
            try:
                tempo = float(partes[COLUNA_TEMPO].strip())
                ch1 = float(partes[COLUNA_CH1].strip())
            except (ValueError, IndexError):
                continue
            amostras.append((tempo, ch1))
    dados = pd.DataFrame(amostras, columns=["Tempo", "CH1"])
    return dados.sort_values(by="Tempo").reset_index(drop=True)


def detectar_pulsos(dados: pd.DataFrame):
    """Retorna instantes e tensões dos picos de CH1."""
    intervalo_amostragem = dados["Tempo"].diff().median()
    distancia_amostras = int(DISTANCIA_MINIMA_PICOS_S / intervalo_amostragem)
    indices, _ = find_peaks(dados["CH1"], height=ALTURA_MINIMA_PICO_V, distance=distancia_amostras)
    return dados["Tempo"].iloc[indices].values, dados["CH1"].iloc[indices].values


def imprimir_resultados(tempos_pulsos: np.ndarray) -> None:
    """Imprime a menor separação e as menores separações entre pulsos."""
    separacoes_ns = np.diff(tempos_pulsos) * 1e9
    indice_menor = int(np.argmin(separacoes_ns))
    menor_ns = separacoes_ns[indice_menor]

    print("\n--- Resultados ---")
    print(f"Menor separação entre pulsos: {menor_ns:.2f} ns ({menor_ns / 1000:.2f} µs)")
    print(f"Ocorreu entre os tempos: {tempos_pulsos[indice_menor]:.9f} s e "
          f"{tempos_pulsos[indice_menor + 1]:.9f} s")
    print(f"\n{NUM_MENORES_SEPARACOES} menores separações encontradas (em ns):")
    for separacao in np.sort(separacoes_ns)[:NUM_MENORES_SEPARACOES]:
        print(f"- {separacao:.2f} ns ({separacao / 1000:.2f} µs)")


def plotar(dados: pd.DataFrame, tempos_pulsos: np.ndarray, tensoes_pulsos: np.ndarray) -> None:
    """Mostra o sinal e os picos detectados."""
    plt.figure(figsize=(10, 5))
    plt.plot(dados["Tempo"], dados["CH1"], label="CH1", color="blue")
    plt.scatter(tempos_pulsos, tensoes_pulsos, color="green", marker="v", s=50,
                label="Picos detectados", zorder=5)
    plt.xlabel("Tempo (s)")
    plt.ylabel("Tensão (V)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arquivo", nargs="?", default="SDS00115.CSV", type=Path)
    parser.add_argument("--sem_grafico", action="store_true", help="não abre a janela do gráfico")
    args = parser.parse_args()

    dados = ler_csv_osciloscopio(args.arquivo)
    if dados.empty:
        print("Nenhum dado válido encontrado no arquivo.")
        return

    tempos_pulsos, tensoes_pulsos = detectar_pulsos(dados)
    print(f"Total de pulsos detectados: {len(tempos_pulsos)}")
    if len(tempos_pulsos) < 2:
        print("Menos de dois pulsos detectados. Não é possível calcular a separação.")
        return

    imprimir_resultados(tempos_pulsos)
    if not args.sem_grafico:
        plotar(dados, tempos_pulsos, tensoes_pulsos)


if __name__ == "__main__":
    main()
