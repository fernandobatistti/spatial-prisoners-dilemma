"""
Figuras didáticas da Seção 5.2, feitas com realizações reais do catálogo (mesma inicialização de
mecanismo_fronteira.uma_rodada, mesmo motor), sem nada desenhado à mão.

  decisao_avanco.pdf      b = 1,45, p = 0,24, semente 2000, passos 11 e 12: um desertor i passa a
                          cooperar; o melhor cooperador que ele vê (j) tem k = 5 e o melhor
                          desertor (l) tem m = 3, e 5 > 3b. A vizinhança de j contém i, que é
                          desertor: por isso k <= 7 num avanço.
  par_8_5.pdf             p = 0,14, semente 2002, o mesmo substrato em b = 1,55 e b = 1,633, os
                          dois lados de 8/5: as trajetórias são idênticas até a primeira
                          divergência, que é feita só de retiradas em b = 1,633; abaixo de 8/5 a
                          colônia ancora, acima ela invade.

Cada sítio mostra o seu ganho com epsilon -> 0: k para um cooperador com k vizinhos
cooperadores e mb para um desertor com m. O programa confere, e imprime, cada fato citado.
Os casos foram achados por busca_canal_retirada.py.
"""
import os
import sys

import numpy as np
import matplotlib.patches as patches
import matplotlib.pyplot as plt

import estilo as E

E.aplicar()
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import busca_canal_retirada as B   # noqa: E402

M_ = B.M_
C, D = M_.INDICE_C, M_.INDICE_D
DIRS = M_.gerar_vizinhanca('moore', 1)


def rotulo(g, nc, r, c, ativo):
    if not ativo[r, c]:
        return ''
    k = int(nc[r, c])
    if g[r, c] == C:
        return f'{k}'
    return '0' if k == 0 else ('b' if k == 1 else f'{k}b')


def janela(ax, g, ativo, centro, n, titulo, contornos=(), molduras=()):
    nc = B.ncoop(g, ativo, DIRS)
    L = g.shape[0]
    r0, c0 = centro[0] - n // 2, centro[1] - n // 2
    for a in range(n):
        for b_ in range(n):
            r, c = (r0 + a) % L, (c0 + b_) % L
            cor = E.PRETO if not ativo[r, c] else (E.COOPERADOR if g[r, c] == C else E.DESERTOR)
            ax.add_patch(patches.Rectangle((b_, a), 1, 1, facecolor=cor, edgecolor='white', lw=0.8))
            txt = rotulo(g, nc, r, c, ativo)
            if txt:
                ax.text(b_ + 0.5, a + 0.53, f'${txt}$', ha='center', va='center', color='white',
                        fontsize=6.2)
    for (rr, cc), cor, est in contornos:          # vizinhança fechada (3 x 3) de um sítio
        a, b_ = (rr - r0) % L, (cc - c0) % L
        ax.add_patch(patches.Rectangle((b_ - 1, a - 1), 3, 3, fill=False, edgecolor=cor, lw=1.4,
                                       ls=est, zorder=5))
    for (rr, cc), cor in molduras:                # um sítio destacado
        a, b_ = (rr - r0) % L, (cc - c0) % L
        ax.add_patch(patches.Rectangle((b_ + 0.06, a + 0.06), 0.88, 0.88, fill=False, edgecolor=cor,
                                       lw=1.6, zorder=6))
    ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(titulo, fontsize=E.TAM_NUMERO, pad=3)


# ------------------------------------------------------------------ o avanço
b, p, s, t = 1.45, 0.24, 2000, 11
i, j, l = (57, 38), (56, 39), (57, 39)
est, ativo = B.trajetoria(101, p, b, s, DIRS, tmax=t + 2)
g0, g1 = est[t], est[t + 1]
nc0 = B.ncoop(g0, ativo, DIRS)
K0, M0, _, _ = B.MF.campos_KM(g0, ativo, DIRS)
print(f'  avanço: i é {"D" if g0[i] == D else "C"} em t = {t} e {"C" if g1[i] == C else "D"} em t+1; '
      f'k_j = {nc0[j]}, m_l = {nc0[l]}, k̂_i = {K0[i]}, m̂_i = {M0[i]}, 5 > 3b: {5 > 3 * b}')
fig, axs = E.figura(1, 2, altura=6.2)
for ax, g, tt in ((axs[0], g0, t), (axs[1], g1, t + 1)):
    janela(ax, g, ativo, i, 9, rf'({"a" if tt == t else "b"}) $t={tt}$',
           molduras=[(i, 'yellow'), (j, 'white'), (l, E.PRETO)] if tt == t else [(i, 'yellow')])
E.salvar(fig, 'decisao_avanco')

# ------------------------------------------------------------------ o mesmo substrato dos dois lados de 8/5
from matplotlib.colors import ListedColormap


def rede(ax, g, ativo, titulo, caixa=None):
    """a rede inteira: cooperadores, desertores e buracos; caixa = janela dos quadros de cima"""
    img = np.where(~ativo, 0, np.where(g == C, 1, 2))
    ax.imshow(img, cmap=ListedColormap([E.PRETO, E.COOPERADOR, E.DESERTOR]), vmin=0, vmax=2,
              interpolation='nearest')
    if caixa is not None:
        (r0, c0), n = caixa
        ax.add_patch(patches.Rectangle((c0 - 0.5, r0 - 0.5), n, n, fill=False, edgecolor='yellow', lw=1.2))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(titulo, fontsize=E.TAM_NUMERO, pad=3)


p, s = 0.14, 2002
b1, b2 = 1.55, 1.633
res = {}
for b in (b1, b2):
    B.MF.configurar_motor(b)
    dsf, tf, _, _ = B.MF.uma_rodada(101, p, b, s, DIRS)
    est, ativo = B.trajetoria(101, p, b, s, DIRS, tmax=tf)
    res[b] = (dsf, tf, est)
print(f'  par: semente {s}, p = {p}: b = {b1} {res[b1][0]} em t = {res[b1][1]}; '
      f'b = {b2} {res[b2][0]} em t = {res[b2][1]}')
e1, e2 = res[b1][2], res[b2][2]
td = next(t for t in range(1, min(len(e1), len(e2))) if not np.array_equal(e1[t], e2[t]))
dif = np.argwhere(e1[td] != e2[td])
tipos = [('retirada em b maior' if (e1[td - 1][r, c] == C and e2[td][r, c] == D and e1[td][r, c] == C)
          else 'outro') for r, c in dif]
print(f'  primeira divergência no passo {td}: {len(dif)} sítios, {tipos.count("retirada em b maior")} '
      f'retiradas só em b = {b2}')
centro = tuple(int(x) for x in np.round(dif.mean(0)))
n = 11
fig = plt.figure(figsize=(E.LARGURA, 12.0 * E.CM))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.35])
ax = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
      fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])]
mold = [(tuple(map(int, v)), 'yellow') for v in dif]
janela(ax[0], e1[td - 1], ativo, centro, n, rf'(a) $t={td - 1}$, comum aos dois')
janela(ax[1], e1[td], ativo, centro, n, rf'(b) $b={E.num(b1)}$, $t={td}$', molduras=mold)
janela(ax[2], e2[td], ativo, centro, n, rf'(c) $b={E.num(b2, 3)}$, $t={td}$', molduras=mold)
caixa = ((centro[0] - n // 2, centro[1] - n // 2), n)
rede(ax[3], e1[-1], ativo, rf'(d) $b={E.num(b1)}$: ancora em $t={res[b1][1]}$', caixa)
rede(ax[4], e2[-1], ativo, rf'(e) $b={E.num(b2, 3)}$: invade em $t={res[b2][1]}$', caixa)
E.salvar(fig, 'par_8_5')
