"""
Figuras B.1 e B.2 — Os ganhos que decidem o destino de pequenos aglomerados
(ganhos_desertor_unico.pdf e ganhos_aglomerado_3x3.pdf), no espírito das Figuras 9.3 e 9.4 de
Nowak (2006).

Os rótulos não são escritos à mão: para cada sítio, o programa conta os vizinhos cooperadores
(vizinhança de Moore, sem autointeração) com nucleo_numpy.py e escreve o ganho correspondente,
k para um cooperador com k vizinhos cooperadores e mb para um desertor com m (epsilon -> 0).
As configurações de t = 1 e t = 2 da Figura B.1 também vêm da dinâmica (passo_racional), com
b = 1,30, no intervalo 6/5 < b < 7/5.
"""
import numpy as np
import matplotlib.patches as patches

import estilo as E
from nucleo_numpy import passo_racional, roll, MOORE

E.aplicar()
C, D = 0, 1


def vizinhos_C(g):
    isC = (g == C).astype(int)
    return sum(roll(isC, dr, dc) for dr, dc in MOORE)


def rotulo(estado, k):
    if estado == C:
        return f'{k}'
    return '0' if k == 0 else ('b' if k == 1 else f'{k}b')


def tabuleiro(ax, g, janela, titulo, so_vizinhanca=False):
    """Desenha o recorte central janela x janela de g, com o ganho de cada sítio."""
    L = g.shape[0]
    c0 = L // 2 - janela // 2
    w = g[c0:c0 + janela, c0:c0 + janela]
    k = vizinhos_C(g)[c0:c0 + janela, c0:c0 + janela]
    for i in range(janela):
        for j in range(janela):
            cor = E.COOPERADOR if w[i, j] == C else E.DESERTOR
            ax.add_patch(patches.Rectangle((j, i), 1, 1, facecolor=cor, edgecolor='white', lw=1.2))
            if so_vizinhanca and w[i, j] == D and k[i, j] == 0:
                continue
            ax.text(j + 0.5, i + 0.52, f'${rotulo(w[i, j], k[i, j])}$', ha='center', va='center',
                    color='white', fontsize=E.TAM_ANOTACAO)
    ax.set_xlim(0, janela); ax.set_ylim(janela, 0)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(titulo, fontsize=E.TAM_NUMERO, pad=3)


def seta(fig, x0, x1, y, texto):
    fig.patches.append(patches.FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure,
                                               arrowstyle='-|>', mutation_scale=8, lw=0.8, color=E.PRETO))
    fig.text((x0 + x1) / 2, y + 0.03, texto, ha='center', va='bottom', fontsize=E.TAM_ANOTACAO,
             transform=fig.transFigure)


# ---------------------------------------------------------------- Figura B.1: desertor único
L, b = 15, 1.30
g0 = np.zeros((L, L), np.int32)
g0[L // 2, L // 2] = D
g1 = passo_racional(g0, 1.0, 0.0, b, 0.0)[0]
g2 = passo_racional(g1, 1.0, 0.0, b, 0.0)[0]
g3 = passo_racional(g2, 1.0, 0.0, b, 0.0)[0]
print(f'  desertores em t = 0, 1, 2, 3 (b = {b}): {[int((x == D).sum()) for x in (g0, g1, g2, g3)]}')

fig = E.figura(1, 3, altura=6.6)[0]
axs = fig.subplots(1, 3, gridspec_kw={'wspace': 0.45}) if False else fig.axes
for a in fig.axes:
    a.remove()
gs = fig.add_gridspec(1, 3, wspace=0.42, left=0.02, right=0.98, top=0.86, bottom=0.04)
tabuleiro(fig.add_subplot(gs[0]), g0, 7, r'(a) $t=0$: um desertor')
tabuleiro(fig.add_subplot(gs[1]), g1, 7, r'(b) $t=1$: quadrado $3\times3$')
tabuleiro(fig.add_subplot(gs[2]), g2, 7, r'(c) $t=2$: cruz, se $7>5b>6$')
seta(fig, 0.325, 0.37, 0.45, r'$8b>8$')
seta(fig, 0.655, 0.70, 0.45, r'$7>5b>6$')
E.salvar(fig, 'ganhos_desertor_unico')

# ---------------------------------------------------------------- Figura B.2: aglomerado 3x3
L = 15
h = np.ones((L, L), np.int32)
c = L // 2
h[c - 1:c + 2, c - 1:c + 2] = C
fig, ax = E.figura(1, 1, altura=5.6, largura=0.45)
tabuleiro(ax, h, 7, r'Aglomerado $3\times3$ de cooperadores', so_vizinhanca=True)
E.salvar(fig, 'ganhos_aglomerado_3x3')
