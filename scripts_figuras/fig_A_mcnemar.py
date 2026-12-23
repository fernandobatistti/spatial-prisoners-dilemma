"""
Apêndice A.11.5: o valor-p do teste exato de McNemar como soma das duas caudas da binomial.

    python fig_A_mcnemar.py      # instantâneo; não lê dados

Sob a hipótese nula, o número de ganhos entre os N pares discordantes segue a binomial de N
tentativas com probabilidade 1/2. O valor-p bilateral é a soma das probabilidades dos placares tão
ou mais desequilibrados que o observado (barras escuras). Dois exemplos do texto:
  (a) g = 6, l = 21 (N = 27): a primeira linha da Tabela 5.3, limiar 5/4, L = 51, p = 0,42;
  (b) g = 47, l = 45 (N = 92): o pior caso das indecisas no confronto em 7/5, L = 801, p = 0,22.
O valor-p vem de scipy.stats.binomtest, a mesma função de tab_5_03_pareado_limiares.py, e o
script confere que ele coincide com a soma das barras escuras.
"""
from math import comb

import numpy as np
from scipy.stats import binomtest

import estilo as E

E.aplicar()

EXEMPLOS = [(6, 21, r'(a) $g=6$, $l=21$'), (47, 45, r'(b) $g=47$, $l=45$')]


def valor_p(g, l):
    """Soma exata das duas caudas, com inteiros: os placares i <= min(g, l) e i >= N - min(g, l)."""
    N, k = g + l, min(g, l)
    caudas = [i for i in range(N + 1) if i <= k or i >= N - k]
    return sum(comb(N, i) for i in caudas) / 2 ** N, caudas


def fmt(v):
    return E.num(v, 3) if v < 0.1 else E.num(v, 2)


fig, axs = E.figura(1, 2, altura=5.6)
for ax, (g, l, titulo) in zip(axs, EXEMPLOS):
    N = g + l
    pv, caudas = valor_p(g, l)
    pv_scipy = binomtest(g, N, 0.5).pvalue
    assert abs(pv - pv_scipy) < 1e-12, (pv, pv_scipy)
    print(f'  g = {g}, l = {l}, N = {N}: valor-p = {pv:.6f} (soma das caudas) = {pv_scipy:.6f} (binomtest)')
    i = np.arange(N + 1)
    prob = np.array([comb(N, k) for k in i]) / 2 ** N
    escuro = np.isin(i, caudas)
    ax.bar(i[~escuro], prob[~escuro], width=0.8, color=E.CINZA_CLARO, edgecolor=E.CINZA, lw=0.4,
           label='placares mais equilibrados que o observado')
    ax.bar(i[escuro], prob[escuro], width=0.8, color=E.CINZA_ESCURO, edgecolor=E.CINZA_ESCURO, lw=0.4,
           label='placares tão ou mais desequilibrados (somam o valor-p)')
    # o eixo cobre a parte visível da distribuição: N/2 mais ou menos 4,5 desvios-padrão
    meio, dp = N / 2, np.sqrt(N) / 2
    x0, x1 = max(-1, int(meio - 4.5 * dp)), min(N + 1, int(np.ceil(meio + 4.5 * dp)))
    fora = prob[(i < x0) | (i > x1)].sum()
    print(f'      probabilidade das barras fora do eixo: {fora:.1e}')
    # seta para o placar observado; o texto fica no canto de cima, à esquerda, onde não há barras
    ax.annotate(rf'observado: ${g}$', xy=(g, prob[g]), xytext=(x0 + 0.03 * (x1 - x0), prob.max() * 0.95),
                ha='left', va='center', fontsize=E.TAM_ANOTACAO,
                arrowprops=dict(arrowstyle='->', color=E.PRETO, lw=0.6, shrinkA=1, shrinkB=1))
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, prob.max() * 1.12)
    ax.set_xlabel(rf'Ganhos $i$ entre os $N={N}$ pares discordantes')
    ax.set_title(rf'{titulo}: valor-p $= {fmt(pv)}$')
axs[0].set_ylabel(r'Probabilidade sob $H_0$')
alcas, rotulos = axs[0].get_legend_handles_labels()
fig.legend(alcas, rotulos, loc='outside lower center', ncol=2, fontsize=E.TAM_ANOTACAO, frameon=False)
E.virgula(*axs, eixos='y')
E.salvar(fig, 'mcnemar_binomial')
