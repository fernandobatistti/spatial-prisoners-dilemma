"""
Figuras 2.27 e 2.28 — Os dois limiares e os três regimes.

    2.27  limiares_eixo.pdf      o eixo da fração de buracos p, com o limiar dinâmico p*_c(b),
                                 o limiar geométrico p_c e os três valores de p da Figura 2.28
    2.28  limiares_exemplos.pdf  o estado final de uma realização em cada regime

O valor de p*_c marcado é a estimativa de ponto do Capítulo 5 para b = 1,07, com sete tamanhos (Tabela 5.1:
0,359; até 24/12/2026, a de quatro tamanhos, 0,356); p_c = 0,592746 (Tabela 2.1). As realizações usam b = 1,07, colônia inicial 9 x 9 no centro de
uma rede 101 x 101 com contorno periódico, sem mutação, e a dinâmica de nucleo_numpy.py
(imitar o melhor, síncrona, Moore, epsilon = 1e-5). Cada realização para quando um
cooperador alcança a distância L/2 - 1 do centro, quando um estado se repete ou em t = 600.

As três realizações ilustram os regimes; não medem nada. Usa-se o mesmo sorteio nas três,
de modo que os buracos de p menor estão contidos nos de p maior, como no Experimento A.
Leva poucos segundos e não depende do Numba.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import estilo as E
from nucleo_numpy import passo_racional

E.aplicar()

B, EPS, L, LADO, SEMENTE, T_MAX = 1.07, 1e-5, 101, 9, 2000, 600
PCDIN, PC = 0.359, 0.592746
CASOS = [(0.30, '(a)', 'a invasão avança'),
         (0.45, '(b)', 'o substrato percola,\nmas a invasão para'),
         (0.66, '(c)', 'o substrato se fragmenta')]
C, D, H = 0, 1, 2


def substrato(p):
    rng = np.random.default_rng(SEMENTE)
    r = rng.random((L, L))                      # o mesmo sorteio em todo p: buracos aninhados
    g = np.full((L, L), D, np.int32)
    c0 = L // 2 - LADO // 2
    g[c0:c0 + LADO, c0:c0 + LADO] = C
    g[r < p] = H
    return g


def evoluir(g):
    c = L // 2
    ii, jj = np.indices((L, L))
    longe = np.maximum(abs(ii - c), abs(jj - c)) >= L // 2 - 1
    vistos = {g.tobytes()}
    for t in range(1, T_MAX + 1):
        g = passo_racional(g, 1.0, 0.0, B, EPS)[0]
        if ((g == C) & longe).any():
            return g, t, 'alcança a borda'
        h = g.tobytes()
        if h in vistos:
            return g, t, 'ancora'
        vistos.add(h)
    return g, T_MAX, 'indecisa'


# ---------------------------------------------------------------- Figura 2.27: o eixo
fig, ax = plt.subplots(figsize=(E.LARGURA, 3.4 * E.CM))
ax.axvspan(0, PCDIN, color=E.AZUL_CLARO, lw=0)
ax.axvspan(PCDIN, PC, color=E.CINZA_CLARO, lw=0)
ax.axvspan(PC, 1, color=E.VERMELHO_CLARO, lw=0)
for x, rot in ((PCDIN, r'$p_c^*(b)$'), (PC, r'$p_c$')):
    ax.axvline(x, color=E.PRETO, lw=1.2)
    ax.text(x, 1.04, rot, ha='center', va='bottom', transform=ax.get_xaxis_transform())
for x0, x1, txt in ((0, PCDIN, 'invasão'), (PCDIN, PC, 'aprisionamento'), (PC, 1, 'substrato\nfragmentado')):
    ax.text((x0 + x1) / 2, 0.62, txt, ha='center', va='center', fontsize=E.TAM_ANOTACAO,
            transform=ax.get_xaxis_transform())
for p, rot, _ in CASOS:
    ax.plot([p], [0.18], marker='v', color=E.PRETO, ms=5, transform=ax.get_xaxis_transform())
    ax.text(p, 0.30, rot, ha='center', va='bottom', fontsize=E.TAM_ANOTACAO,
            transform=ax.get_xaxis_transform())
ax.set_xlim(0, 1)
ax.set_yticks([])
ax.set_xlabel(r'Fração de buracos $p$')
E.virgula(ax, eixos='x')
E.salvar(fig, 'limiares_eixo')

# ---------------------------------------------------------------- Figura 2.28: as realizações
cores = [E.COOPERADOR, E.DESERTOR, E.BURACO]
cmap = ListedColormap(cores)
fig, axs = E.figura(1, 3, altura=6.6)
for ax, (p, rot, desc) in zip(axs, CASOS):
    g, t, res = evoluir(substrato(p))
    print(f'  p = {p:.2f}: {res} em t = {t}; {int((g == C).sum())} cooperadores')
    ax.imshow(g, cmap=cmap, vmin=0, vmax=2, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'{rot} $p={E.num(p, 2)}$: {desc}', fontsize=E.TAM_ANOTACAO)
    ax.set_xlabel(f'a colônia {res} em $t={t}$', fontsize=E.TAM_ANOTACAO)
fig.legend(handles=[Patch(facecolor=cores[0], edgecolor='k', lw=0.4, label='Cooperador'),
                    Patch(facecolor=cores[1], edgecolor='k', lw=0.4, label='Desertor'),
                    Patch(facecolor=cores[2], edgecolor='k', lw=0.4, label='Buraco')],
           loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02))
E.salvar(fig, 'limiares_exemplos')
