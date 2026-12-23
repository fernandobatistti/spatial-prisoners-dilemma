"""
Figura 5.3 (Seção 5.1.4): os três estimadores do limiar dinâmico contra o tamanho da rede, nos seis valores
de b com os sete tamanhos (L = 51 a 3201, 400 realizações por ponto, tetos de 3000 passos até L = 401, 6000
em 801, 12 000 em 1601 e 24 000 em 3201, indecisas contadas como não alcance).

    python tabelas_limiar.py          # antes, uma vez: grava resultados_verificacao/tabelas_limiar.json
    python fig_5_03_estimadores_L.py  # segundos; só lê o JSON

Em cada painel, um valor de b, com L em escala logarítmica:
  - quadrados: a meia altura p_1/2(L), com a banda de 68% da reamostragem das sementes; tracejado: o ajuste
    p_1/2(L) = p_inf + a L^(-psi) aos sete tamanhos, cujo limite p_inf é a estimativa superior;
  - círculos: o cruzamento do território entre tamanhos consecutivos, em sqrt(L1 L2), o meio do par na
    escala logarítmica, com a banda de 68%;
  - triângulos: a cota p0(L) de cada tamanho (o primeiro p da grade a partir do qual nenhuma das 400
    realizações alcança a borda, nele e acima); falta onde a grade daquele tamanho não chega a ela;
  - à direita, o resultado: a barra cinza vai do cruzamento do maior par à cota, o intervalo sem ajuste,
    e o ponto preto é a estimativa de ponto, com a sua barra.
Não refaz nenhuma conta: os números são os de tabelas_limiar.py (os mesmos das Tabelas 5.1 e 5.5).
Imprime os valores desenhados.
"""
import json
import os
import sys

import numpy as np

import estilo as E

E.aplicar()
AQUI = os.path.dirname(os.path.abspath(__file__))
ARQ = os.path.join(AQUI, 'resultados_verificacao', 'tabelas_limiar.json')
B_SEIS = (1.07, 1.29, 1.367, 1.45, 1.55, 1.633)
X_RESULTADO = 6400          # posição, no eixo de L, da coluna do resultado

if not os.path.exists(ARQ):
    sys.exit(f'[ERRO] não achei {os.path.relpath(ARQ, AQUI)}: rode antes  python tabelas_limiar.py')
J = json.load(open(ARQ, encoding='utf-8'))['b']


def par(chave):
    a, c = (int(x) for x in chave.split('-'))
    return a, c


fig, axs = E.figura(2, 3, altura=10.6)
axs = axs.ravel()
for k, b in enumerate(B_SEIS):
    ax, d = axs[k], J.get(f'{b:g}')
    if d is None:
        ax.set_visible(False)
        print(f'b = {b}: sem dados no JSON')
        continue
    Ls = [int(L) for L in d['Ls']]
    # meia altura e o ajuste
    y = np.array([d['meia_altura'][str(L)] for L in Ls], float)
    lo = np.array([d['meia_altura_banda'][str(L)][0] for L in Ls], float)
    hi = np.array([d['meia_altura_banda'][str(L)][1] for L in Ls], float)
    ax.errorbar(Ls, y, yerr=[y - lo, hi - y], fmt='s', color=E.VERMELHO, ms=3.0, mfc='white', mew=0.9,
                elinewidth=0.8, zorder=4)
    if d['extrapolacao'] is not None and d['amplitude'] is not None:
        xx = np.geomspace(40, 9000, 200)
        ax.plot(xx, d['extrapolacao'] + d['amplitude'] * xx ** (-d['psi']), '--', color=E.VERMELHO, lw=0.8, zorder=2)
    # cruzamentos
    xs, cz, clo, chi = [], [], [], []
    for chave, v in d['cruzamento'].items():
        if v is None:
            continue
        a, c = par(chave)
        xs.append(np.sqrt(a * c))
        cz.append(v)
        clo.append(d['cruzamento_banda'][chave][0])
        chi.append(d['cruzamento_banda'][chave][1])
    cz, clo, chi = np.array(cz), np.array(clo), np.array(chi)
    ax.errorbar(xs, cz, yerr=[cz - clo, chi - cz], fmt='o', color=E.AZUL, ms=3.0, mfc='white', mew=0.9,
                elinewidth=0.8, zorder=4)
    # cotas por tamanho (indecisas = travadas)
    Lp = [int(L) for L, v in d['p0'].items() if v[0] is not None]
    ax.plot(Lp, [d['p0'][str(L)][0] for L in Lp], 'v', color=E.CINZA_ESCURO, ms=3.4, mfc='none', mew=0.9, zorder=3)
    # o resultado: intervalo sem ajuste e estimativa de ponto
    ax.plot([X_RESULTADO] * 2, [d['cruzamento_final'], d['cota']], '-', color=E.CINZA, lw=4.0,
            solid_capstyle='butt', zorder=1)
    ax.errorbar([X_RESULTADO], [d['ponto']], yerr=[[d['barra']], [d['barra']]], fmt='o', color=E.PRETO, ms=3.0,
                elinewidth=0.9, zorder=5)
    ax.set_xscale('log')
    ax.set_xlim(38, 9500)
    ax.set_xticks([51, 101, 201, 401, 801, 1601, 3201])
    ax.set_xticklabels(['$51$', '', '$201$', '', '$801$', '', '$3201$'])
    ax.xaxis.set_minor_locator(E.mticker.NullLocator())
    ax.set_title(rf'$b={E.num(b)}$')
    ax.grid(ls=':')
    if k % 3 == 0:
        ax.set_ylabel(r'Fração de buracos $p$')
    if k >= 3:
        ax.set_xlabel(r'Tamanho da rede $L$')
    E.virgula(ax, eixos='y')
    print(f'b = {b}: p_1/2 ' + ', '.join(f'{L}: {v:.4f}' for L, v in zip(Ls, y)))
    print('          cruzamentos ' + ', '.join(f'{x:.0f}: {v:.4f}' for x, v in zip(xs, cz)))
    print('          p0 ' + ', '.join(f'{L}: {d["p0"][str(L)][0]:.4f}' for L in Lp))
    print(f'          intervalo sem ajuste {d["cruzamento_final"]:.4f} a {d["cota"]:.4f}; '
          f'ponto {d["ponto"]:.4f} ± {d["barra"]:.4f}; extrapolação {d["extrapolacao"]:.4f} (psi {d["psi"]:.3f})')

h = [E.plt.Line2D([], [], ls='', marker='s', color=E.VERMELHO, mfc='white', ms=3.0, mew=0.9),
     E.plt.Line2D([], [], ls='--', color=E.VERMELHO, lw=0.8),
     E.plt.Line2D([], [], ls='', marker='o', color=E.AZUL, mfc='white', ms=3.0, mew=0.9),
     E.plt.Line2D([], [], ls='', marker='v', color=E.CINZA_ESCURO, mfc='none', ms=3.4, mew=0.9),
     E.plt.Line2D([], [], ls='-', color=E.CINZA, lw=4.0, solid_capstyle='butt'),
     E.plt.Line2D([], [], ls='', marker='o', color=E.PRETO, ms=3.0)]
rot = [r'$p_{1/2}(L)$', 'ajuste', 'cruzamento', r'$p_0(L)$', 'intervalo sem ajuste', 'estimativa de ponto']
opc = dict(ncol=6, fontsize=E.TAM_ANOTACAO, handlelength=1.6, columnspacing=1.0)
try:
    fig.legend(h, rot, loc='outside lower center', **opc)        # matplotlib 3.7 ou mais novo
except ValueError:
    fig.legend(h, rot, loc='upper center', bbox_to_anchor=(0.5, 0.0), **opc)
E.salvar(fig, 'limiar_tamanho_finito')
