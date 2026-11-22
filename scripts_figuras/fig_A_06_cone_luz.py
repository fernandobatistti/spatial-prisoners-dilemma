"""
Figura A.6 — Cone de luz da invasão por imitação (cone_luz.pdf), Apêndice A.8.4.

(a), (b) Esquema do passo de indução numa rede pequena com buracos: os números são as
distâncias químicas ell até a colônia inicial (ell = 0); em cinza, os desertores dentro do
cone ell <= t. Um desertor i com ell(i) = t + 1 só pode passar a cooperar copiando um vizinho
cooperador j, que no instante t tem ell(j) <= t; logo ell(i) <= ell(j) + 1 <= t + 1.
(c)-(f) Simulação do jogo (imitar o melhor, atualização síncrona, sem mutação, vizinhança de
Moore, b = 1,15, epsilon = 0) numa rede 61x61 com fração de buracos p = 0,20 e colônia
inicial 5x5 no centro; os painéis mostram o recorte central 35x35. A colônia (azul) nunca
sai do cone ell <= t (azul e cinza); o script confere isso em todos os passos e imprime quantos sítios
da camada ell = t são cooperadores.
"""
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec

import estilo as E
from nucleo_numpy import passo_racional

E.aplicar()

MOORE = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
COR_C = np.array([0.0, 0.0, 1.0])
COR_D = np.array([1.0, 0.70, 0.70])
COR_B = np.array([0.0, 0.0, 0.0])
COR_CONE = np.array([0.80, 0.80, 0.80])        # desertores dentro do cone (ell <= t)


def dist_quimica(occ, fontes, periodica):
    L0, L1 = occ.shape
    d = -np.ones(occ.shape, int)
    fila = deque()
    for f in zip(*np.where(fontes)):
        d[f] = 0; fila.append(f)
    while fila:
        y, x = fila.popleft()
        for dy, dx in MOORE:
            v = (y + dy, x + dx)
            if periodica:
                v = (v[0] % L0, v[1] % L1)
            elif not (0 <= v[0] < L0 and 0 <= v[1] < L1):
                continue
            if occ[v] and d[v] < 0:
                d[v] = d[y, x] + 1; fila.append(v)
    return d


def contorno(ax, mask, lw=1.3):
    """Contorno tracejado da região mask (arestas entre células dentro e fora)."""
    L0, L1 = mask.shape
    m = np.pad(mask, 1)
    efeito = [pe.withStroke(linewidth=lw + 1.2, foreground="white")]
    for y in range(L0 + 1):
        for x in range(L1):
            if m[y, x + 1] != m[y + 1, x + 1]:
                ax.plot((x - 0.5, x + 0.5), (y - 0.5, y - 0.5), color=E.PRETO, lw=lw,
                        ls=(0, (2.2, 1.4)), path_effects=efeito, solid_capstyle='butt')
    for y in range(L0):
        for x in range(L1 + 1):
            if m[y + 1, x] != m[y + 1, x + 1]:
                ax.plot((x - 0.5, x - 0.5), (y - 0.5, y + 0.5), color=E.PRETO, lw=lw,
                        ls=(0, (2.2, 1.4)), path_effects=efeito, solid_capstyle='butt')


def imagem(estado, cone):
    img = np.zeros(estado.shape + (3,))
    img[estado == 0] = COR_C
    img[estado == 1] = COR_D
    img[(estado == 1) & cone] = COR_CONE
    img[estado == 2] = COR_B
    return img


def esquema(ax_a, ax_b):
    # rede 7 x 10 com buracos escolhidos à mão; colônia inicial = sítio (3, 0)
    H = ['.......##.',
         '..#.......',
         '.....#..#.',
         '...#......',
         '.#....#...',
         '......#.#.',
         '..#.......']
    occ = np.array([[c != '#' for c in linha] for linha in H])
    fontes = np.zeros_like(occ); fontes[3, 0] = True
    d = dist_quimica(occ, fontes, periodica=False)
    t = 2
    est_t = np.where(occ, 1, 2)
    est_t[(d >= 0) & (d <= t)] = 0
    est_t[4, 2] = 1                            # um sítio do cone que ainda é desertor
    j, i = (2, 2), (2, 3)                     # j: cooperador com ell = t; i: vizinho com ell = t + 1
    assert d[j] == t and d[i] == t + 1
    est_t1 = est_t.copy(); est_t1[i] = 0
    for ax, est, tt, tit in ((ax_a, est_t, t, r'(a) Instante $t$'),
                             (ax_b, est_t1, t + 1, r'(b) Instante $t+1$')):
        ax.imshow(imagem(est, (d >= 0) & (d <= tt)), interpolation='none')
        for k in range(occ.shape[0] + 1):
            ax.axhline(k - 0.5, color='white', lw=0.6)
        for k in range(occ.shape[1] + 1):
            ax.axvline(k - 0.5, color='white', lw=0.6)
        for (y, x), v in np.ndenumerate(d):
            if v >= 0:
                ax.text(x, y, str(v), ha='center', va='center', fontsize=E.TAM_ANOTACAO,
                        color='white' if est[y, x] == 0 else E.PRETO)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(tit + rf', com $t={2}$: cone $\ell\le{tt}$', fontsize=E.TAM_NUMERO)
    from matplotlib.patches import Rectangle
    for ax in (ax_a, ax_b):
        for (y, x), nome in ((j, 'j'), (i, 'i')):
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, ec=E.PRETO, lw=2.0,
                                   zorder=6))
            ax.text(x + 0.42, y - 0.40, nome, color=E.PRETO, fontsize=E.TAM_NUMERO, ha='right',
                    va='top', style='italic', zorder=7,
                    path_effects=[pe.withStroke(linewidth=2, foreground='white')])
    ax_b.annotate('', xy=(i[1] - 0.12, i[0] + 0.30), xytext=(j[1] + 0.12, j[0] + 0.30),
                  arrowprops=dict(arrowstyle='-|>', color='white', lw=1.0, mutation_scale=7),
                  zorder=8)
    ax_b.text(0.5, -0.06, r'$i$ copia $j$: $\ell(i)\le\ell(j)+1\le t+1$', transform=ax_b.transAxes,
              ha='center', va='top', fontsize=E.TAM_NUMERO)
    ax_a.text(0.5, -0.06, r'cooperadores só em $\ell\le t$', transform=ax_a.transAxes,
              ha='center', va='top', fontsize=E.TAM_NUMERO)


PARAM = dict(L=61, p=0.20, n0=5, b=1.15, eps=0.0, semente=5, instantes=(0, 3, 6, 12))


def simulacao(axs):
    P = PARAM
    g = np.random.default_rng(P['semente'])
    L, c, h = P['L'], P['L'] // 2, P['n0'] // 2
    grid = np.ones((L, L), int)
    grid[c - h:c + h + 1, c - h:c + h + 1] = 0
    grid[g.random((L, L)) < P['p']] = 2
    d = dist_quimica(grid != 2, grid == 0, periodica=True)
    k = 0
    for t in range(max(P['instantes']) + 1):
        if t > 0:
            grid, *_ = passo_racional(grid, 1.0, 0.0, P['b'], P['eps'])
        C = grid == 0
        assert ((d[C] >= 0) & (d[C] <= t)).all(), 'cooperador fora do cone'
        if t in P['instantes']:
            ax = axs[k]; k += 1
            r = 17                               # recorte central (a colônia não passa de t = 12)
            sl = (slice(c - r, c + r + 1), slice(c - r, c + r + 1))
            ax.imshow(imagem(grid[sl], ((d >= 0) & (d <= t))[sl]), interpolation='none')
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(rf'({"cdef"[k - 1]}) $t={t}$', fontsize=E.TAM_NUMERO)
            cam = d == t
            print(f'  t={t}: cooperadores {int(C.sum())}; camada ell=t: {int((C & cam).sum())}'
                  f' de {int(cam.sum())} sítios')


def main():
    fig = plt.figure(figsize=(E.LARGURA, 12.2 * E.CM))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.05, 1])
    ax_a = fig.add_subplot(gs[0, 0:2]); ax_b = fig.add_subplot(gs[0, 2:4])
    esquema(ax_a, ax_b)
    simulacao([fig.add_subplot(gs[1, k]) for k in range(4)])
    from matplotlib.patches import Patch
    itens = [Patch(fc=COR_C, label='cooperadores (colônia)'),
             Patch(fc=COR_CONE, label=r'desertores com $\ell\le t$ (dentro do cone)'),
             Patch(fc=COR_D, label=r'desertores com $\ell>t$'),
             Patch(fc=COR_B, label='buracos')]
    fig.legend(handles=itens, loc='outside lower center', ncol=4, fontsize=E.TAM_ANOTACAO,
               handlelength=1.2, columnspacing=1.0)
    E.salvar(fig, 'cone_luz')


if __name__ == '__main__':
    main()
