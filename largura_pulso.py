#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Análise da largura de pulso a 50% da profundidade (anodo do tubo GM).

Processa as formas de onda para cada condição experimental (diretório
correspondente ao resistor de anodo R) e gera os arquivos CSV associados
das seguintes figuras:
    - pulso_exemplo_<nome>.png       : pulso individual de exemplo.
    - curvas_alinhadas_<nome>.png    : N pulsos alinhados, curva média,
                                       linha de base, mínimo e nível 50%.
    - residuos_<nome>.png            : resíduos em relação a curva média.
    - rms_<nome>.png                 : RMS dos resíduos por aquisição.
    - estatistica_largura_<nome>.png : painel estatístico (6 gráficos).

Deslocamento do eixo temporal em "curvas_alinhadas" e "residuos":
    O instante definido por SHIFT_X_US torna-se a nova origem (0 us),
    descartando amostras anteriores, enquanto o limite superior original
    (XMAX_ORIGINAL_US) é remapeado para (XMAX_ORIGINAL_US - SHIFT_X_US).

Projeto: Desenvolvimento e caracterização de um contador Geiger-Müller de baixo custo baseado no tubo Geiger M4011 integrado ao Arduino Nano
Instituição: Instituto de Física, Universidade Federal de Uberlândia (UFU)
Autor: Willi Kendrick Dias Acacio
Orientador: Prof. Dr. Mauricio Foschini
Data: 2026-10-21
Versão: 1.0.0

Uso:
    python3 largura_pulso.py R180 R270 ... \\
        --resistencias resistencias.csv \\
        --saida res_largura
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore", category=RuntimeWarning)  # NaN em estatísticas de amostras pequenas


# ============================================================================ #
# Parâmetros experimentais (definidos manualmente a partir de observações)
# ============================================================================ #
MIN_PONTOS_ARQUIVO = 100            # mínimo de amostras válidas por arquivo CSV
PERCENTIL_LSB = 25                  # percentil das diferenças usado para estimar o LSB
DIVISOR_AMOSTRAS_LINHA_BASE = 4     # a linha de base usa o primeiro quarto do registro
MIN_AMOSTRAS_LINHA_BASE = 50        # ... com no mínimo este número de amostras
MIN_PONTOS_BUSCA = 10               # mínimo de pontos na janela de busca do pulso
FATOR_LSB_PROFUNDIDADE_MIN = 8      # profundidade mínima do pulso = 8 x LSB (passo de quantização)
FRACAO_INICIO_PULSO = 0.1           # início do pulso: 10% da profundidade máxima
MIN_AMOSTRAS_PRE_PULSO = 20         # mínimo de amostras antes do pulso para a linha de base
JANELA_INCLINACAO_DESCIDA_US = 0.4  # meia-janela da inclinação local na descida (µs)
JANELA_INCLINACAO_SUBIDA_US = 3.0   # meia-janela da inclinação local na subida (µs)
LIMIAR_OUTLIER_MAD = 3.5            # |escore MAD| acima do qual a largura é outlier
FATOR_CURVA_ATIPICA = 3             # curva atípica: RMS > mediana + 3 x MAD do RMS


# ============================================================================ #
# Constantes de plotagem (edite aqui para mudar o recorte do eixo X)
# ============================================================================ #
SHIFT_X_US = 10.0          # o valor 10 do eixo original agora é 0
XMAX_ORIGINAL_US = 50.0    # limite superior no eixo original (antes do shift)
XMAX_PLOT_US = XMAX_ORIGINAL_US - SHIFT_X_US   # = 40 por padrão


# ============================================================================ #
# Leitura
# ============================================================================ #
def carregar_csv(caminho: Path):
    """Siglent (SDS) ou Tektronix: tempo na coluna 3, CH1 na coluna 4. Devolve t (µs) e V."""
    raw = pd.read_csv(caminho, header=None, names=list(range(8)), dtype=str, skip_blank_lines=True)
    t = pd.to_numeric(raw[3], errors="coerce")
    v = pd.to_numeric(raw[4], errors="coerce")
    ok = t.notna() & v.notna()
    t_us, v1 = t[ok].to_numpy() * 1e6, v[ok].to_numpy()
    if len(t_us) < MIN_PONTOS_ARQUIVO or not np.all(np.diff(t_us) > 0):
        raise ValueError("formato inesperado (poucos pontos ou tempo não crescente)")
    return t_us, v1


def estima_lsb(v):
    d = np.diff(np.unique(np.round(v, 5)))
    d = d[d > 0]
    return float(np.percentile(d, PERCENTIL_LSB)) if len(d) else np.nan


# ============================================================================ #
# Medida da largura
# ============================================================================ #
def medir_largura(d, dt, frac, i_max, i_lo, i_hi):
    nivel = frac * d[i_max]
    idx = np.where(d[i_lo:i_hi + 1] >= nivel)[0]
    if len(idx) == 0:
        return None
    i_down = i_lo + int(idx[0])
    i_last = i_lo + int(idx[-1])
    i_up = min(i_last + 1, len(d) - 1)
    passos = i_up - i_down
    if i_down > 0 and d[i_down] != d[i_down - 1]:
        t_d = (i_down - 1) + (nivel - d[i_down - 1]) / (d[i_down] - d[i_down - 1])
    else:
        t_d = float(i_down)
    if d[i_last] != d[i_up]:
        t_u = i_last + (d[i_last] - nivel) / (d[i_last] - d[i_up])
    else:
        t_u = float(i_up)
    return dict(nivel_d=float(nivel), i_down=i_down, i_up=i_up, passos=int(passos), largura_us=float(passos * dt),
                largura_interp_us=float((t_u - t_d) * dt),
                buracos=int(np.sum(d[i_down:i_last + 1] < nivel)))


def inclinacao(d, dt, i_c, meia_us):
    h = max(int(round(meia_us / dt)), 3)
    lo, hi = max(i_c - h, 0), min(i_c + h + 1, len(d))
    return float(abs(np.polyfit(np.arange(lo, hi) * dt, d[lo:hi], 1)[0]))


def analisa_arquivo(caminho, args):
    t, v = carregar_csv(caminho)
    dt = float(np.median(np.diff(t)))
    lsb = estima_lsb(v)
    n0 = max(len(v) // DIVISOR_AMOSTRAS_LINHA_BASE, MIN_AMOSTRAS_LINHA_BASE)
    dev = v - np.median(v[:n0])
    pol = -1 if (-dev.min()) >= dev.max() else 1
    if args.polaridade == "neg":
        pol = -1
    elif args.polaridade == "pos":
        pol = 1
    d_r = pol * dev
    near = np.abs(t) <= args.busca_us
    if near.sum() < MIN_PONTOS_BUSCA or d_r[near].max() < FATOR_LSB_PROFUNDIDADE_MIN * lsb:
        near = np.ones(len(t), bool)
    ids = np.where(near)[0]
    i_max_r = int(ids[np.argmax(d_r[ids])])
    i_on = int(ids[np.where(d_r[ids] >= FRACAO_INICIO_PULSO * d_r[i_max_r])[0][0]])
    pre = t < t[i_on] - args.margem_us
    if pre.sum() < MIN_AMOSTRAS_PRE_PULSO:
        raise ValueError("linha de base pré-pulso curta demais")
    V0, sig = float(v[pre].mean()), float(v[pre].std(ddof=1))
    d = pol * (v - V0)
    i_max = int(ids[np.argmax(d[ids])])
    i_lo = max(i_max - int(round(args.esq_us / dt)), 0)
    i_hi = min(i_max + int(round(args.dir_us / dt)), len(d) - 1)
    m = medir_largura(d, dt, args.frac, i_max, i_lo, i_hi)
    if m is None:
        raise ValueError("pulso sem cruzamento do nível")
    n_pre, n_pos = int(round(args.pre_us / dt)), int(round(args.pos_us / dt))
    s, e = m["i_down"] - n_pre, m["i_down"] + n_pos
    seg = d[s:e + 1] if (s >= 0 and e < len(d)) else None
    out = dict(arquivo=caminho.name, dt_us=dt, lsb_V=lsb, V0_V=V0, sigma_base_V=sig, n_base=int(pre.sum()),
               V_min_V=float(v[i_max]), t_min_us=float(t[i_max]), profundidade_V=float(d[i_max]),
               V_nivel50_V=float(V0 + pol * m["nivel_d"]),
               pol=pol, **m)
    s_d = inclinacao(d, dt, m["i_down"], JANELA_INCLINACAO_DESCIDA_US)
    s_u = inclinacao(d, dt, m["i_up"], JANELA_INCLINACAO_SUBIDA_US)
    out.update(inclinacao_descida_V_us=s_d, inclinacao_subida_V_us=s_u,
               incerteza_quant_us=float((lsb / np.sqrt(12)) * np.sqrt(1 / s_d ** 2 + 1 / s_u ** 2)))
    out["t_descida_us"] = float(t[m["i_down"]])
    out["t_subida_us"] = float(t[m["i_up"]])
    return out, seg


# ============================================================================ #
# Estatística
# ============================================================================ #
def boot_ic(x, rng, B=2000):
    if len(x) < 3:
        return (np.nan, np.nan)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return tuple(np.percentile(m, [2.5, 97.5]))


def estatisticas(x, dt, rng, B):
    x = np.asarray(x, float)
    n = len(x)
    r = dict(n=n, media_us=float(x.mean()), mediana_us=float(np.median(x)), resolucao_passo_us=dt)
    if n < 2:
        return r
    s = float(x.std(ddof=1))
    sem = s / np.sqrt(n)
    tc = float(stats.t.ppf(0.975, n - 1))
    q1, q3 = np.percentile(x, [25, 75])
    mad = float(stats.median_abs_deviation(x, scale="normal"))
    lo, hi = boot_ic(x, rng, B)
    r.update(desvio_padrao_us=s, erro_padrao_us=sem, t_student_95=tc, IC95_t_inf_us=float(x.mean() - tc * sem),
             IC95_t_sup_us=float(x.mean() + tc * sem), IC95_boot_inf_us=float(lo), IC95_boot_sup_us=float(hi),
             minimo_us=float(x.min()), maximo_us=float(x.max()), amplitude_us=float(np.ptp(x)), Q1_us=float(q1),
             Q3_us=float(q3), IQR_us=float(q3 - q1), MAD_us=mad, CV_pct=float(100 * s / x.mean()),
             assimetria=float(stats.skew(x)) if n > 2 else np.nan, curtose=float(stats.kurtosis(x)) if n > 3 else np.nan,
             shapiro_p=float(stats.shapiro(x)[1]) if 3 <= n <= 5000 else np.nan)
    return r


def largura_curva(dm, dt, frac):
    return medir_largura(dm, dt, frac, int(np.argmax(dm)), 0, len(dm) - 1)


# ============================================================================ #
# Figuras separadas
# ============================================================================ #
def fmt_ptbr(valor, casas):
    """Formata número com vírgula decimal (padrão do texto do TCC)."""
    return f"{valor:.{casas}f}".replace(".", ",")


def eixos_decimal_ptbr(ax):
    """Usa vírgula como separador decimal nos rótulos dos eixos."""
    formatador = FuncFormatter(lambda valor, _: f"{valor:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(formatador)
    ax.yaxis.set_major_formatter(formatador)


def estilizar_eixos(ax, tamanho_rotulo):
    """Padroniza ticks, grades e separador decimal de um eixo."""
    ax.tick_params(which="major", direction="out", length=6, labelsize=tamanho_rotulo)
    ax.tick_params(which="minor", direction="out", length=3)
    ax.minorticks_on()
    ax.grid(which="major", alpha=0.5, lw=0.8)
    ax.grid(which="minor", alpha=0.25, lw=0.4)
    eixos_decimal_ptbr(ax)


def _fig_pulso_exemplo(nome, ex, t, v, saida):
    """Figura 1: UM pulso (o mais próximo da mediana) com baseline, 50%, mínimo e cruzamentos.
    Eixo X em tempo absoluto (não usa SHIFT_X_US)."""
    fig, ax = plt.subplots(figsize=(11, 8), dpi=110)

    ax.plot(t, v, "-", color="black", lw=1.8, label="Queda de tensão no tubo")
    ax.axhline(ex["V0_V"], color="green", ls="--", lw=1.6,
               label=f"Tensão inicial: {fmt_ptbr(ex['V0_V'], 1)} V")
    ax.axhline(ex["V_nivel50_V"], color="tab:orange", ls="--", lw=1.6,
               label=f"50% da profundidade: {fmt_ptbr(ex['V_nivel50_V'], 1)} V")
    ax.plot(ex["t_min_us"], ex["V_min_V"], "o", color="navy", ms=9, zorder=5,
            label=f"Mínimo: {fmt_ptbr(ex['V_min_V'], 0)} V")
    ax.plot([ex["t_descida_us"], ex["t_subida_us"]],
            [ex["V_nivel50_V"]] * 2, "o", color="tab:orange", ms=9, zorder=5,
            label="Pontos de descida e subida")

    ax.set_xlabel("Tempo (µs)", fontsize=15)
    ax.set_ylabel("Tensão (V)", fontsize=15)
    estilizar_eixos(ax, tamanho_rotulo=12)
    ax.legend(loc="lower right", fontsize=12, framealpha=0.95, edgecolor="black")

    fig.tight_layout()
    fig.savefig(saida / f"pulso_exemplo_{nome}.png", dpi=150)
    plt.close(fig)


def _fig_curvas_alinhadas(nome, df, curva, args, saida):
    """Figura 2: N curvas alinhadas a 50% + curva média (com corte e shift no eixo X)."""
    tt_raw = np.asarray(curva["t"])
    D = curva["D"]
    dm = np.asarray(curva["dm"])
    mc = curva["mc"]
    V0m = float(df["V0_V"].mean())
    pol = int(df["pol"].iloc[0])
    nivel_d = V0m + pol * mc["nivel_d"]
    dt_med = float(df["dt_us"].median())

    mask = tt_raw >= SHIFT_X_US
    tt_plot = tt_raw[mask] - SHIFT_X_US
    D_plot = D[:, mask]
    dm_plot = dm[mask]

    i_min_dm_raw = int(np.argmax(dm))
    t_min_dm = float(tt_raw[i_min_dm_raw] - SHIFT_X_US)
    V_min_dm = float(V0m + pol * dm[i_min_dm_raw])

    t_down_plot = mc["i_down"] * dt_med - SHIFT_X_US
    t_up_plot = mc["i_up"] * dt_med - SHIFT_X_US

    fig, ax = plt.subplots(figsize=(11, 8), dpi=110)

    for k, row in enumerate(D_plot, 1):
        ax.plot(tt_plot, V0m + pol * np.asarray(row), lw=0.6, color="0.7",
                label="curvas individuais" if k == 1 else None)
    ax.plot(tt_plot, V0m + pol * dm_plot, "k", lw=2.0, label="curva média")
    ax.axhline(V0m, color="green", ls="--", lw=1.6,
               label=f"Tensão inicial: {fmt_ptbr(V0m, 1)} V")
    ax.axhline(nivel_d, color="tab:orange", ls="--", lw=1.6,
               label=f"50% da profundidade: {fmt_ptbr(nivel_d, 1)} V")
    if 0 <= t_min_dm <= XMAX_PLOT_US:
        ax.plot(t_min_dm, V_min_dm, "o", color="navy", ms=9, zorder=5,
                label=f"Mínimo: {fmt_ptbr(V_min_dm, 0)} V")
    
    pts_t = [t for t in (t_down_plot, t_up_plot) if 0 <= t <= XMAX_PLOT_US]
    if pts_t:
        ax.plot(pts_t, [nivel_d] * len(pts_t), "o", color="tab:orange", ms=9, zorder=5,
                label="Pontos de descida e subida")

    ax.set_xlim(0, XMAX_PLOT_US)
    ax.set_xlabel("Tempo (µs)", fontsize=15)
    ax.set_ylabel("Tensão (V)", fontsize=15)
    estilizar_eixos(ax, tamanho_rotulo=12)
    ax.legend(loc="lower right", fontsize=11, framealpha=0.95, edgecolor="black")

    fig.tight_layout()
    fig.savefig(saida / f"curvas_alinhadas_{nome}.png", dpi=150)
    plt.close(fig)


def _fig_residuos(nome, df, curva, saida):
    """Figura 3: resíduo de cada curva vs. curva média (com corte e shift no eixo X)."""
    tt_raw = np.asarray(curva["t"])
    R = curva["R"]
    lsb = float(df["lsb_V"].median())

    mask = tt_raw >= SHIFT_X_US
    tt_plot = tt_raw[mask] - SHIFT_X_US
    R_plot = R[:, mask]

    fig, ax = plt.subplots(figsize=(11, 6), dpi=110)
    for k, row in enumerate(R_plot, 1):
        ax.plot(tt_plot, row, lw=0.6, alpha=0.65,
                label="resíduo individual" if k == 1 else None)
    ax.axhspan(-lsb / 2, lsb / 2, color="tab:orange", alpha=0.20,
               label="±LSB/2")
    ax.axhline(0, color="k", lw=0.8)

    ax.set_xlim(0, XMAX_PLOT_US)
    ax.set_xlabel("Tempo (µs)", fontsize=13)
    ax.set_ylabel("Resíduo (V)", fontsize=13)
    estilizar_eixos(ax, tamanho_rotulo=11)
    ax.legend(loc="best", fontsize=11, framealpha=0.95, edgecolor="black")

    fig.tight_layout()
    fig.savefig(saida / f"residuos_{nome}.png", dpi=150)
    plt.close(fig)


def _fig_rms(nome, curva, saida):
    """Figura 4: RMS do resíduo de cada curva (barras)."""
    fig, ax = plt.subplots(figsize=(9, 6), dpi=110)
    x = np.arange(1, len(curva["rms"]) + 1)
    ax.bar(x, curva["rms"], color="C0", edgecolor="black", lw=0.5)
    ax.axhline(np.median(curva["rms"]), color="red", ls="--", lw=1.3,
               label=f"mediana = {fmt_ptbr(np.median(curva['rms']), 3)} V")

    ax.set_xlabel("arquivo (ordem de aquisição)", fontsize=13)
    ax.set_ylabel("RMS do resíduo (V)", fontsize=13)
    ax.tick_params(which="major", direction="out", length=6, labelsize=11)
    ax.grid(which="major", alpha=0.5, lw=0.8)
    ax.legend(loc="best", fontsize=11, framealpha=0.95, edgecolor="black")

    fig.tight_layout()
    fig.savefig(saida / f"rms_{nome}.png", dpi=150)
    plt.close(fig)


def _fig_estatistica(nome, df, r, W, saida):
    """Figura 5: 6 painéis estatísticos da largura."""
    n = len(W)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), dpi=110)
    ax[0, 0].hist(W, bins=max(5, int(np.sqrt(n)) + 1), color="C0", alpha=0.7)
    ax[0, 0].axvline(W.mean(), color="k", label=f"média {fmt_ptbr(W.mean(), 3)} µs")
    if n > 1:
        ax[0, 0].axvspan(r["larg_IC95_t_inf_us"], r["larg_IC95_t_sup_us"],
                         color="k", alpha=0.12, label="IC95% (t)")
    if "largura_curva_media_us" in r:
        ax[0, 0].axvline(r["largura_curva_media_us"], color="r", ls="--",
                         label=f"curva média {fmt_ptbr(r['largura_curva_media_us'], 3)} µs")
        ax[0, 0].axvspan(r["curva_media_IC95_boot_inf_us"],
                         r["curva_media_IC95_boot_sup_us"], color="r", alpha=0.10)
    ax[0, 0].set_title("distribuição das larguras individuais")
    ax[0, 0].set_xlabel("largura (µs)")
    ax[0, 0].legend(fontsize=7)
    ax[0, 1].plot(df["ordem"], W, "o-", ms=4, lw=0.6)
    ax[0, 1].axhline(W.mean(), color="k")
    if n > 1:
        ax[0, 1].axhline(W.mean() + 2 * r["larg_desvio_padrao_us"], color="k", ls=":")
        ax[0, 1].axhline(W.mean() - 2 * r["larg_desvio_padrao_us"], color="k", ls=":")
    if "largura_curva_media_us" in r:
        ax[0, 1].axhline(r["largura_curva_media_us"], color="r", ls="--")
    ax[0, 1].set_title("largura x ordem de aquisição (±2s pontilhado)")
    ax[0, 1].set_xlabel("arquivo")
    if n > 2:
        stats.probplot(W - W.mean(), dist="norm", plot=ax[0, 2])
        ax[0, 2].set_title("Q-Q normal dos resíduos das larguras")
    ax[1, 0].bar(df["ordem"], df["residuo_largura_us"],
                 color=np.where(df["outlier_MAD35"], "r", "C0"))
    ax[1, 0].set_title("resíduo da largura (largura − média)")
    ax[1, 0].set_xlabel("arquivo")
    ax[1, 0].set_ylabel("µs")
    ax[1, 1].plot(df["profundidade_V"], W, "o", ms=4)
    ax[1, 1].set_title("largura x profundidade do pulso")
    ax[1, 1].set_xlabel("profundidade (V)")
    ax[1, 1].set_ylabel("µs")
    ax[1, 2].plot(df["largura_interp_us"], W, "o", ms=4)
    lim = [min(W.min(), df["largura_interp_us"].min()), max(W.max(), df["largura_interp_us"].max())]
    ax[1, 2].plot(lim, lim, "k--", lw=0.8)
    ax[1, 2].set_title("largura por passos x interpolada")
    ax[1, 2].set_xlabel("interpolada (µs)")
    ax[1, 2].set_ylabel("passos x dt (µs)")
    for x in ax.flat:
        x.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(saida / f"estatistica_largura_{nome}.png", dpi=150)
    plt.close(fig)


# ============================================================================ #
# Condição (uma pasta = um valor de R)
# ============================================================================ #
def processa_condicao(nome, arquivos, args, saida, pasta):
    rng = np.random.default_rng(args.semente)
    linhas, segs = [], []
    for p in arquivos:
        try:
            r, seg = analisa_arquivo(p, args)
        except Exception as e:
            print(f"   [AVISO] {p.name}: {e}")
            continue
        r["ordem"] = len(linhas) + 1
        r["alinhado"] = seg is not None
        linhas.append(r)
        segs.append(seg)
    if not linhas:
        return None
    df = pd.DataFrame(linhas)
    dt = float(df["dt_us"].median())
    W, Wi = df["largura_us"].to_numpy(), df["largura_interp_us"].to_numpy()
    est = estatisticas(W, dt, rng, args.bootstrap)
    est_i = estatisticas(Wi, dt, rng, args.bootstrap)
    n = len(W)
    res = W - W.mean()
    df["residuo_largura_us"] = res
    sd = W.std(ddof=1) if n > 1 else np.nan
    df["z"] = res / sd if n > 1 and sd > 0 else np.nan
    mad = stats.median_abs_deviation(W, scale="normal") if n > 2 else np.nan
    df["z_robusto_MAD"] = (W - np.median(W)) / mad if (n > 2 and mad > 0) else np.nan
    df["outlier_MAD35"] = df["z_robusto_MAD"].abs() > LIMIAR_OUTLIER_MAD
    ordem = df["ordem"].to_numpy()
    tend = {}
    if n >= 4:
        lr = stats.linregress(ordem, W)
        tend = dict(tendencia_inclinacao_us_por_arquivo=float(lr.slope), tendencia_p=float(lr.pvalue),
                    spearman_rho=float(stats.spearmanr(ordem, W)[0]), spearman_p=float(stats.spearmanr(ordem, W)[1]),
                    durbin_watson=float(np.sum(np.diff(res) ** 2) / np.sum(res ** 2)))
        dep = df["profundidade_V"].to_numpy()
        if np.ptp(dep) > 0:
            tend.update(corr_largura_profundidade_r=float(stats.pearsonr(dep, W)[0]),
                        corr_largura_profundidade_p=float(stats.pearsonr(dep, W)[1]))
    ok = [s is not None for s in segs]
    comp = {}
    curva = None
    if sum(ok) >= 2:
        L = min(len(s) for s in segs if s is not None)
        D = np.vstack([s[:L] for s in segs if s is not None])
        dmax_i = D.max(axis=1)
        dm = D.mean(axis=0)
        mc = largura_curva(dm, dt, args.frac)
        dn = (D / dmax_i[:, None]).mean(axis=0)
        mcn = largura_curva(dn, dt, args.frac)
        Wk = W[np.array(ok)]
        wb, mb = [], []
        for _ in range(args.bootstrap):
            idx = rng.integers(0, len(D), len(D))
            c = D[idx].mean(axis=0)
            ab = np.where(c >= args.frac * c.max())[0]
            wb.append((ab[-1] - ab[0] + 1) * dt)
            mb.append(Wk[idx].mean())
        wb, mb = np.array(wb), np.array(mb)
        delta = mc["largura_us"] - Wk.mean()
        dlo, dhi = np.percentile(wb - mb, [2.5, 97.5])
        sem_ = Wk.std(ddof=1) / np.sqrt(len(Wk))
        comp = dict(n_curvas_media=int(len(D)), largura_media_dos_arquivos_us=float(Wk.mean()),
                    largura_curva_media_us=mc["largura_us"], largura_curva_media_interp_us=mc["largura_interp_us"],
                    largura_curva_media_normalizada_us=mcn["largura_us"] if mcn else np.nan,
                    passos_curva_media=mc["passos"],
                    diferenca_curva_menos_media_us=float(delta), diferenca_em_passos=float(delta / dt),
                    diferenca_IC95_boot_inf_us=float(dlo), diferenca_IC95_boot_sup_us=float(dhi),
                    curva_media_erro_boot_us=float(wb.std(ddof=1)),
                    curva_media_IC95_boot_inf_us=float(np.percentile(wb, 2.5)),
                    curva_media_IC95_boot_sup_us=float(np.percentile(wb, 97.5)),
                    z_diferenca_sobre_SEM=float(delta / sem_) if sem_ > 0 else np.nan,
                    ttest_1amostra_p=float(stats.ttest_1samp(Wk, mc["largura_us"])[1]) if len(Wk) > 2 else np.nan,
                    wilcoxon_p=float(stats.wilcoxon(Wk - mc["largura_us"])[1]) if (len(Wk) >= 6 and np.any(Wk != mc["largura_us"])) else np.nan,
                    diferenca_menor_que_1_passo=bool(abs(delta) < dt))
        R = D - dm
        rms = R.std(axis=1)
        df.loc[df["alinhado"], "rms_residuo_curva_V"] = rms
        madr = stats.median_abs_deviation(rms, scale="normal")
        df.loc[df["alinhado"], "curva_atipica"] = (rms - np.median(rms)) > FATOR_CURVA_ATIPICA * madr if madr > 0 else False
        n_pre = int(round(args.pre_us / dt))
        tt = (np.arange(L) - n_pre) * dt
        tt_shift = tt - tt.min()
        curva = dict(t=tt_shift, D=D, dm=dm, dn=dn, mc=mc, mcn=mcn, R=R, rms=rms, wb=wb, mb=mb)
        pd.DataFrame(dict(t_us=tt_shift, profundidade_media_V=dm, desvio_V=D.std(axis=0, ddof=1),
                          erro_padrao_V=D.std(axis=0, ddof=1) / np.sqrt(len(D)),
                          profundidade_normalizada_media=dn)).to_csv(
            saida / f"curva_media_{nome}.csv", index=False, float_format="%.5g")
    blocos = {}
    if args.bloco and n >= 2 * args.bloco:
        b = (df["ordem"].to_numpy() - 1) // args.bloco + 1
        df["bloco"] = b
        grupos = [W[b == k] for k in sorted(set(b)) if (b == k).sum() >= 2]
        blocos = dict(n_blocos=int(len(set(b))),
                      medias_us=[float(W[b == k].mean()) for k in sorted(set(b))],
                      desvios_us=[float(W[b == k].std(ddof=1)) if (b == k).sum() > 1 else np.nan for k in sorted(set(b))])
        if len(grupos) >= 2:
            blocos.update(anova_p=float(stats.f_oneway(*grupos)[1]),
                          kruskal_p=float(stats.kruskal(*grupos)[1]))
    df.to_csv(saida / f"largura_por_arquivo_{nome}.csv", index=False, float_format="%.6g")
    resumo = dict(condicao=nome, n_arquivos=n, dt_us=dt,
                  **{f"larg_{k}": v for k, v in est.items() if k != "resolucao_passo_us"},
                  **{f"interp_{k}": v for k, v in est_i.items() if k in ("media_us", "desvio_padrao_us", "erro_padrao_us")},
                  **tend, **comp,
                  **({f"bloco_{k}": v for k, v in blocos.items() if k in ("n_blocos", "anova_p", "kruskal_p")}),
                  n_outliers_MAD35=int(df["outlier_MAD35"].sum()),
                  n_curvas_atipicas=int(df.get("curva_atipica", pd.Series([False])).sum()),
                  lsb_V=float(df["lsb_V"].median()), ruido_base_V=float(df["sigma_base_V"].median()),
                  incerteza_quant_por_arquivo_us=float(df["incerteza_quant_us"].mean()),
                  inclinacao_subida_V_us=float(df["inclinacao_subida_V_us"].median()),
                  razao_desvio_sobre_quant=float(sd / df["incerteza_quant_us"].mean()) if n > 1 else np.nan,
                  profundidade_media_V=float(df["profundidade_V"].mean()))
    if not args.sem_figuras:
        figuras(nome, df, curva, resumo, args, saida, pasta)
    return resumo, df


# ============================================================================ #
# figuras + CSV de cada condição
# ============================================================================ #
def figuras(nome, df, curva, r, args, saida, pasta,
            gerar_figura=True, gerar_csv=True):

    W = df["largura_us"].to_numpy()
    n = len(W)
    dt_med = float(df["dt_us"].median())

    i_ex = int(np.argmin(np.abs(W - np.median(W))))
    ex = df.iloc[i_ex]
    t_ex, v_ex = carregar_csv(pasta / ex["arquivo"])
    if t_ex is not None:
        m = (t_ex >= ex["t_min_us"] - 10) & (t_ex <= ex["t_min_us"] + 40)
        if gerar_figura:
            _fig_pulso_exemplo(nome, ex, t_ex[m], v_ex[m], saida)
        if gerar_csv:
            meta = dict(arquivo=ex["arquivo"],
                        V0_V=float(ex["V0_V"]),
                        V_nivel50_V=float(ex["V_nivel50_V"]))
            trace = pd.DataFrame({"tipo": "traco", "t_us": t_ex[m], "V": v_ex[m], **meta})
            pontos = pd.DataFrame({
                "tipo": ["minimo", "descida_50", "subida_50"],
                "t_us": [ex["t_min_us"], ex["t_descida_us"], ex["t_subida_us"]],
                "V":    [ex["V_min_V"],  ex["V_nivel50_V"], ex["V_nivel50_V"]],
                **{k: [v, v, v] for k, v in meta.items()},
            })
            pd.concat([trace, pontos], ignore_index=True).to_csv(
                saida / f"pulso_exemplo_{nome}.csv", index=False)

    if curva is not None:
        if gerar_figura:
            _fig_curvas_alinhadas(nome, df, curva, args, saida)
            _fig_residuos(nome, df, curva, saida)
            _fig_rms(nome, curva, saida)

        if gerar_csv:
            tt_raw = np.asarray(curva["t"])
            D, dm, mc = curva["D"], np.asarray(curva["dm"]), curva["mc"]
            V0m = float(df["V0_V"].mean())
            pol = int(df["pol"].iloc[0])
            nivel_d = V0m + pol * mc["nivel_d"]
            lsb = float(df["lsb_V"].median())

            # corte + shift do eixo X (mesmo critério dos gráficos)
            mask = tt_raw >= SHIFT_X_US
            tt_plot = tt_raw[mask] - SHIFT_X_US

            # marcadores (no referencial do PLOT, ou seja, após o shift)
            t_down_plot = mc["i_down"] * dt_med - SHIFT_X_US
            t_up_plot = mc["i_up"] * dt_med - SHIFT_X_US
            marca_d = np.zeros(len(tt_plot), dtype=bool)
            marca_u = np.zeros(len(tt_plot), dtype=bool)
            if len(tt_plot) and 0 <= t_down_plot <= tt_plot.max():
                marca_d[int(np.argmin(np.abs(tt_plot - t_down_plot)))] = True
            if len(tt_plot) and 0 <= t_up_plot <= tt_plot.max():
                marca_u[int(np.argmin(np.abs(tt_plot - t_up_plot)))] = True

            dados2 = {"t_us": tt_plot}
            for k, row in enumerate(D[:, mask], 1):
                dados2[f"curva_{k:02d}"] = V0m + pol * np.asarray(row)
            dados2["curva_media"] = V0m + pol * dm[mask]
            dados2["V_inicial"] = np.full(len(tt_plot), V0m)
            dados2["nivel_d"] = np.full(len(tt_plot), nivel_d)
            dados2["marcador_descida_50"] = marca_d
            dados2["marcador_subida_50"] = marca_u
            pd.DataFrame(dados2).to_csv(
                saida / f"curvas_alinhadas_{nome}.csv", index=False)

            dados3 = {"t_us": tt_plot}
            for k, row in enumerate(curva["R"][:, mask], 1):
                dados3[f"residuo_{k:02d}"] = np.asarray(row)
            dados3["lsb_V"] = np.full(len(tt_plot), lsb)
            pd.DataFrame(dados3).to_csv(
                saida / f"residuos_{nome}.csv", index=False)

            pd.DataFrame({"indice_arquivo": np.arange(1, len(curva["rms"]) + 1),
                          "rms_V": np.asarray(curva["rms"])}).to_csv(
                saida / f"rms_{nome}.csv", index=False)

    if gerar_figura:
        _fig_estatistica(nome, df, r, W, saida)


# ============================================================================ #
# largura x resistência com ajuste linear
# ============================================================================ #
def r_kohm_do_nome(nome):
    nums = re.findall(r"(\d+(?:[.,]\d+)?)\s*([kKM]?)", nome)
    if len(nums) != 1:
        return None
    val, un = float(nums[0][0].replace(",", ".")), nums[0][1]
    return val * 1000.0 if un == "M" else val


def le_resistencias(resumos, args):
    mapa = {}
    if args.resistencias:
        m = pd.read_csv(args.resistencias, comment="#", skipinitialspace=True)
        m.columns = [c.strip() for c in m.columns]
        mapa = dict(zip(m["condicao"].astype(str), m["R_kohm"].astype(float)))
    out = []
    for r in resumos:
        R = mapa.get(r["condicao"], r_kohm_do_nome(r["condicao"]))
        if R is None:
            print(f"   [AVISO] não consegui obter R (kΩ) de '{r['condicao']}': use --resistencias arquivo.csv")
        out.append(R)
    return out


def salva_csv(df, caminho, args):
    if args.csv_br:
        df.to_csv(caminho, index=False, sep=";", decimal=",", encoding="utf-8-sig", float_format="%.6g")
    else:
        df.to_csv(caminho, index=False, float_format="%.8g")


def ajuste_linear(x, y, err=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    lr = stats.linregress(x, y)
    res = y - (lr.intercept + lr.slope * x)
    sres = float(np.sqrt(np.sum(res ** 2) / (n - 2))) if n > 2 else np.nan
    r2 = float(lr.rvalue ** 2)
    out = dict(n=n, intercepto_a_us=float(lr.intercept),
               erro_a_us=float(lr.intercept_stderr) if n > 2 else np.nan,
               inclinacao_b_us_por_kohm=float(lr.slope),
               erro_b_us_por_kohm=float(lr.stderr) if n > 2 else np.nan,
               R2=r2, R2_ajustado=float(1 - (1 - r2) * (n - 1) / (n - 2)) if n > 2 else np.nan,
               p_inclinacao=float(lr.pvalue) if n > 2 else np.nan, rmse_us=sres,
               DW_residuos=float(np.sum(np.diff(res) ** 2) / np.sum(res ** 2)) if n > 3 and np.sum(res ** 2) > 0 else np.nan)
    pond = None
    if err is not None and n > 2 and np.all(np.asarray(err) > 0):
        try:
            p, c = curve_fit(lambda xx, aa, bb: aa + bb * xx, x, y,
                             sigma=np.asarray(err, float), absolute_sigma=True)
            chi2 = float(np.sum(((y - (p[0] + p[1] * x)) / err) ** 2))
            cr = chi2 / (n - 2)
            esc = np.sqrt(max(cr, 1.0))
            pond = dict(n=n, intercepto_a_us=float(p[0]),
                        erro_a_us=float(np.sqrt(c[0, 0]) * esc),
                        inclinacao_b_us_por_kohm=float(p[1]),
                        erro_b_us_por_kohm=float(np.sqrt(c[1, 1]) * esc),
                        chi2_reduzido=cr, erro_b_formal=float(np.sqrt(c[1, 1])))
        except Exception:
            pond = None
    return out, pond, res


def banda(x, y, xg):
    n = len(x)
    lr = stats.linregress(x, y)
    yg = lr.intercept + lr.slope * xg
    if n <= 2:
        return yg, np.full_like(xg, np.nan), np.full_like(xg, np.nan)
    s = np.sqrt(np.sum((y - (lr.intercept + lr.slope * x)) ** 2) / (n - 2))
    sxx = np.sum((x - x.mean()) ** 2)
    h = stats.t.ppf(0.975, n - 2) * s * np.sqrt(1 / n + (xg - x.mean()) ** 2 / sxx)
    return yg, yg - h, yg + h


def salva_fig(fig, base, args):
    for ext in args.formatos:
        fig.savefig(f"{base}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def txt_eq(p):
    e_b = f" ± {p['erro_b_us_por_kohm']:.2g}" if np.isfinite(p["erro_b_us_por_kohm"]) else ""
    return f"y = {p['intercepto_a_us']:.3g} + ({p['inclinacao_b_us_por_kohm']:.3g}{e_b}) x ;  R² = {p['R2']:.3f}"


def _fig_residuos_ajuste(serie, ajuste, k, saida, args):
    """Resíduos do ajuste linear em função de R, com faixa de ±1 RMSE."""
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    rmse = ajuste["rmse_us"]
    if np.isfinite(rmse):
        ax.axhspan(-rmse, rmse, color="orange", alpha=0.15, label="±1 RMSE")
    ax.axhline(0, color="k", lw=0.8)
    ax.errorbar(serie["x"], serie["res"], serie["e"], fmt=serie["mk"], color=serie["cor"], capsize=3)
    ax.set_xlabel("Resistência (kΩ)")
    ax.set_ylabel("Resíduo do ajuste linear (µs)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    eixos_decimal_ptbr(ax)
    salva_fig(fig, str(saida / f"residuos{k}_{serie['nome']}"), args)


def grafico_final(resumos, args, saida):
    resistencias_kohm = le_resistencias(resumos, args)
    d = pd.DataFrame(resumos)
    d["R_kohm"] = resistencias_kohm
    d = d.dropna(subset=["R_kohm"]).sort_values("R_kohm").reset_index(drop=True)
    if len(d) < 2:
        print("   Gráfico final pulado: preciso de pelo menos 2 condições com R conhecido.")
        return
    x = d["R_kohm"].to_numpy()
    xg = np.linspace(x.min(), x.max(), 200)
    series = {}
    if "largura_curva_media_us" in d and d["largura_curva_media_us"].notna().sum() >= 2:
        s1 = d.dropna(subset=["largura_curva_media_us"])
        series["1"] = dict(nome="curva_media", rotulo="largura da curva média",
                           x=s1["R_kohm"].to_numpy(), y=s1["largura_curva_media_us"].to_numpy(),
                           e=s1["curva_media_erro_boot_us"].to_numpy(), cor="C3", mk="s", d=s1)
    series["2"] = dict(nome="media_das_larguras", rotulo="média das larguras dos arquivos",
                       x=x, y=d["larg_media_us"].to_numpy(),
                       e=d["larg_erro_padrao_us"].to_numpy() if "larg_erro_padrao_us" in d else None,
                       cor="C0", mk="o", d=d)
    param_rows = []
    for k, S in series.items():
        pol_, pond, res = ajuste_linear(S["x"], S["y"], S["e"])
        S["fit"], S["pond"], S["res"] = pol_, pond, res
        S["yg"], S["lo"], S["hi"] = banda(S["x"], S["y"], xg)
        if args.fit_ponderado and pond is not None:
            S["yg"] = pond["intercepto_a_us"] + pond["inclinacao_b_us_por_kohm"] * xg
        param_rows.append(dict(serie=S["rotulo"], metodo="mínimos quadrados ordinários", **pol_))
        if pond:
            param_rows.append(dict(serie=S["rotulo"], metodo="ponderado (1/erro²)", **pond))
        dd = pd.DataFrame({"R_kohm": S["x"], "largura_us": S["y"],
                           "erro_us": S["e"] if S["e"] is not None else np.nan})
        dd["n_arquivos"] = S["d"]["n_arquivos"].to_numpy()
        dd["condicao"] = S["d"]["condicao"].to_numpy()
        salva_csv(dd, saida / f"grafico{k}_{S['nome']}.csv", args)
        salva_csv(pd.DataFrame({"R_kohm": xg, "y_ajuste_us": S["yg"],
                                "banda95_inf_us": S["lo"], "banda95_sup_us": S["hi"]}),
                  saida / f"grafico{k}_{S['nome']}_reta_ajuste.csv", args)
        rd = pd.DataFrame({"R_kohm": S["x"], "residuo_us": res})
        salva_csv(rd, saida / f"residuos{k}_{S['nome']}.csv", args)
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
        ax.errorbar(S["x"], S["y"], S["e"], fmt=S["mk"], color=S["cor"], capsize=3, label=S["rotulo"])
        ax.plot(xg, S["yg"], "-", color="k", lw=1.2, label=txt_eq(pol_).replace(".", ","))
        if np.all(np.isfinite(S["lo"])):
            ax.fill_between(xg, S["lo"], S["hi"], color="k", alpha=0.10, label="banda de confiança 95%")
        ax.set_xlabel("Resistência (kΩ)")
        ax.set_ylabel("Largura a 50% da profundidade (µs)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        eixos_decimal_ptbr(ax)
        salva_fig(fig, str(saida / f"grafico{k}_{S['nome']}"), args)
        _fig_residuos_ajuste(S, pol_, k, saida, args)
    salva_csv(pd.DataFrame(param_rows), saida / "parametros_ajuste_linear.csv", args)
    print("\nAJUSTE LINEAR (largura x resistência):")
    for k, S in series.items():
        print(f"   {S['rotulo']}: {txt_eq(S['fit'])} ; p = {S['fit']['p_inclinacao']:.3g} ; n = {S['fit']['n']}")


# ============================================================================ #
# Programa principal
# ============================================================================ #
def lista_csv(p: Path):
    return sorted([f for f in p.iterdir() if f.suffix.lower() == ".csv"])


def main():
    parser = argparse.ArgumentParser(description="Largura do pulso a 50% da profundidade.")
    parser.add_argument("entradas", nargs="+", help="pastas (uma por condição) ou arquivos .csv (um conjunto)")
    parser.add_argument("--saida", default="res_largura")
    parser.add_argument("--frac", type=float, default=0.5, help="fração da profundidade (0,5 = 50%%)")
    parser.add_argument("--polaridade", default="auto", choices=["auto", "neg", "pos"])
    parser.add_argument("--bloco", type=int, default=0)
    parser.add_argument("--busca_us", type=float, default=100.0)
    parser.add_argument("--margem_us", type=float, default=3.0)
    parser.add_argument("--esq_us", type=float, default=20.0)
    parser.add_argument("--dir_us", type=float, default=300.0)
    parser.add_argument("--pre_us", type=float, default=15.0)
    parser.add_argument("--pos_us", type=float, default=300.0)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--semente", type=int, default=1)
    parser.add_argument("--resistencias", default=None)
    parser.add_argument("--csv_br", action="store_true")
    parser.add_argument("--formatos", nargs="+", default=["png", "pdf"])
    parser.add_argument("--fit_ponderado", action="store_true")
    parser.add_argument("--sem_figuras", action="store_true")
    args = parser.parse_args()
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    caminhos_entrada = [Path(x) for x in args.entradas]
    condicoes = [(p.name, lista_csv(p), p) for p in caminhos_entrada if p.is_dir()]
    arquivos_soltos = [p for p in caminhos_entrada if p.is_file()]
    if arquivos_soltos:
        condicoes.append(("conjunto", sorted(arquivos_soltos), arquivos_soltos[0].parent))
    resumos = []
    for nome, arquivos_condicao, pasta in condicoes:
        print(f"\n== {nome}: {len(arquivos_condicao)} arquivos")
        res = processa_condicao(nome, arquivos_condicao, args, saida, pasta)
        if res is None:
            continue
        resumo, df = res
        resumos.append(resumo)
        imprime(resumo)
    if resumos:
        pd.DataFrame(resumos).to_csv(saida / "resumo_condicoes.csv", index=False, float_format="%.6g")
        with open(saida / "resumo_condicoes.json", "w", encoding="utf-8") as arquivo_json:
            json.dump(resumos, arquivo_json, indent=1, default=float)
        if len(resumos) > 1:
            grafico_final(resumos, args, saida)
    print(f"\nResultados em {saida.resolve()}")


def imprime(r):
    print(f"   n = {r['n_arquivos']}, dt = {r['dt_us']:.3g} µs, LSB = {r['lsb_V']:.3g} V, ruído = {r['ruido_base_V']:.2f} V")
    print(f"   Resolução por quantização ≈ {r['incerteza_quant_por_arquivo_us']:.2f} µs")
    if "larg_desvio_padrao_us" in r:
        print(f"   LARGURA: média = {r['larg_media_us']:.3f} µs ; s = {r['larg_desvio_padrao_us']:.3f} µs ; "
              f"EP = {r['larg_erro_padrao_us']:.3f} µs ; IC95% (t) = [{r['larg_IC95_t_inf_us']:.3f}, {r['larg_IC95_t_sup_us']:.3f}]")
    if "largura_curva_media_us" in r:
        print(f"   CURVA MÉDIA: {r['largura_curva_media_us']:.3f} µs ; "
              f"diferença = {r['diferenca_curva_menos_media_us']:+.3f} µs")
    if "tendencia_p" in r:
        print(f"   ORDEM: inclinação = {r['tendencia_inclinacao_us_por_arquivo']:+.4f} µs/arq (p = {r['tendencia_p']:.3f})")


if __name__ == "__main__":
    main()
