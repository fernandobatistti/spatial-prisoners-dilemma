"""
Figura 2.23 — O algoritmo de queima passo a passo (queima_passos.pdf).

(a) von Neumann e (b) Moore numa rede sem buracos, instantes t = 0 a 3; (c) Moore no limiar
de percolação, p = p_c, com buracos (rede 27x27, t = 0, 3, 6, 12). Vermelho: frente (sítios que pegam fogo no instante t,
à distância química ell = t da origem; são N_cam(t) sítios). Cinza: sítios já queimados.
Contorno azul: todos os N_queima(t) sítios queimados até t, frente incluída. Imprime, para
(c), N_queima(t) e o valor (2t+1)^2 que a queima de Moore teria sem buracos.

Confere as contagens exatas da rede sem buracos usadas no Apêndice A.8.1:
von Neumann, N_cam = 4t e N_queima = 2t^2 + 2t + 1; Moore, N_cam = 8t e N_queima = (2t+1)^2.
"""
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.ndimage import label

import estilo as E

E.aplicar()

VN = [(-1, 0), (1, 0), (0, -1), (0, 1)]
MOORE = VN + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
INTACTO = np.array([1.0, 1.0, 1.0])
QUEIMADO = np.array([0.62, 0.62, 0.62])
FRENTE = np.array([1.0, 0.0, 0.0])
BURACO = np.array([0.0, 0.0, 0.0])


def queima(occ, origem, viz):
    """Distância química (instante de queima) de cada sítio a partir da origem; -1 se nunca
    queima. Busca em largura: cada rodada incendeia os vizinhos intactos da frente."""
    L = occ.shape[0]
    t = -np.ones(occ.shape, int)
    t[origem] = 0
    fila = deque([origem])
    while fila:
        y, x = fila.popleft()
        for dy, dx in viz:
            v = (y + dy, x + dx)
            if 0 <= v[0] < L and 0 <= v[1] < L and occ[v] and t[v] < 0:
                t[v] = t[y, x] + 1
                fila.append(v)
    return t


def contorno(ax, mask, cor, lw):
    """Contorno das células de mask (arestas entre célula dentro e célula fora)."""
    L = mask.shape[0]
    m = np.pad(mask, 1)
    segs = []
    for y in range(L + 1):
        for x in range(L):
            if m[y, x + 1] != m[y + 1, x + 1]:
                segs.append(((x - 0.5, x + 0.5), (y - 0.5, y - 0.5)))
    for y in range(L):
        for x in range(L + 1):
            if m[y + 1, x] != m[y + 1, x + 1]:
                segs.append(((x - 0.5, x - 0.5), (y - 0.5, y + 0.5)))
    for xs, ys in segs:
        ax.plot(xs, ys, color=cor, lw=lw, solid_capstyle='projecting')


def painel(ax, occ, tq, t, grade, lw_cont):
    L = occ.shape[0]
    img = np.zeros((L, L, 3))
    img[occ] = INTACTO
    img[~occ] = BURACO
    img[(tq >= 0) & (tq < t)] = QUEIMADO
    img[tq == t] = FRENTE
    ax.imshow(img, interpolation='none')
    if grade:
        for k in range(L + 1):
            ax.axhline(k - 0.5, color='#bbbbbb', lw=0.4 if L < 15 else 0.2)
            ax.axvline(k - 0.5, color='#bbbbbb', lw=0.4 if L < 15 else 0.2)
    contorno(ax, (tq >= 0) & (tq <= t), E.AZUL, lw_cont)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
    n_cam = int((tq == t).sum()); n_q = int(((tq >= 0) & (tq <= t)).sum())
    ax.set_title(rf'$t=\ell={t}$', fontsize=E.TAM_NUMERO, pad=2)
    ax.text(0.5, -0.04, rf'$N_{{\mathrm{{cam}}}}={n_cam}$' '\n' rf'$N_{{\mathrm{{queima}}}}={n_q}$',
            transform=ax.transAxes, ha='center', va='top', fontsize=E.TAM_ANOTACAO)
    return n_cam, n_q


def main():
    fig, axs = plt.subplots(3, 4, figsize=(E.LARGURA, 15.6 * E.CM))
    fig.get_layout_engine().set(h_pad=0.06, hspace=0.12)
    # (a), (b) rede sem buracos
    L = 9; c = L // 2
    occ = np.ones((L, L), bool)
    for lin, (viz, nome) in enumerate(((VN, 'von Neumann'), (MOORE, 'Moore'))):
        tq = queima(occ, (c, c), viz)
        for col, t in enumerate(range(4)):
            n_cam, n_q = painel(axs[lin, col], occ, tq, t, True, 1.4)
            if nome == 'von Neumann':
                assert n_cam == (4 * t if t else 1) and n_q == 2 * t * t + 2 * t + 1
            else:
                assert n_cam == (8 * t if t else 1) and n_q == (2 * t + 1) ** 2
        axs[lin, 0].set_ylabel(rf'({"ab"[lin]}) {nome}' '\n' 'sem buracos', fontsize=E.TAM_NUMERO)
    # (c) Moore no limiar
    L = 27; c = L // 2
    g = np.random.default_rng(11)
    while True:
        occ = g.random((L, L)) >= 0.592746
        occ[c, c] = True
        tq = queima(occ, (c, c), MOORE)
        if tq.max() >= 16 and ((tq >= 0) & (tq <= 12)).sum() > 100:
            break
    TC = (0, 3, 6, 12)
    for col, t in enumerate(TC):
        painel(axs[2, col], occ, tq, t, True, 1.0)
    axs[2, 0].set_ylabel('(c) Moore, $p=p_c$' '\n' 'com buracos', fontsize=E.TAM_NUMERO)
    print(f'  (c): N_queima(t) = ' + ', '.join(
        f't={t}: {int(((tq >= 0) & (tq <= t)).sum())}' for t in TC[1:]) +
        f'   (sem buracos: {", ".join(str((2 * t + 1) ** 2) for t in TC[1:])})')
    itens = [Patch(fc=FRENTE, ec='none', label=r'frente: sítios com $\ell=t$ ($N_{\mathrm{cam}}$)'),
             Patch(fc=QUEIMADO, ec='none', label=r'já queimados ($\ell<t$)'),
             Line2D([], [], color=E.AZUL, lw=1.4, label=r'contorno dos $N_{\mathrm{queima}}$ sítios com $\ell\le t$'),
             Patch(fc=INTACTO, ec='#999999', lw=0.5, label='intactos'),
             Patch(fc=BURACO, ec='none', label='buracos')]
    fig.legend(handles=itens, loc='outside lower center', ncol=3, fontsize=E.TAM_ANOTACAO,
               handlelength=1.4, columnspacing=1.2)
    E.salvar(fig, 'queima_passos')


if __name__ == '__main__':
    main()
