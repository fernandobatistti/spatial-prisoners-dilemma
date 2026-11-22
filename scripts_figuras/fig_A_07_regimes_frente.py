"""
Figura A.7 — Evolução de uma frente reta (regimes_frente.pdf), Apêndice A.9.1.

Jogo de imitar o melhor, atualização síncrona, vizinhança de Moore, R = 1, S = P = 0, T = b,
rede periódica 40x40 com cooperadores nas colunas 0-19 e desertores nas 20-39; os painéis
mostram a janela de linhas 14-25 e colunas 14-27, nos instantes t = 0 a 3.
  (a) b = 1,5, sem buracos: a frente avança uma coluna por passo (b < 5/3);
  (b) b = 1,8, sem buracos: a frente fica parada (5/3 < b < 2);
  (c) b = 1,5, com fração de buracos p = 0,12 (semente 9): a frente avança onde pode, e
      cooperadores recuam localmente, o que numa rede sem buracos exigiria b > 8/3.
Contorno amarelo: sítios que mudaram de estratégia naquele passo. O script confere os três
comportamentos e imprime o número de avanços e recuos na janela.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import estilo as E
from nucleo_numpy import passo_racional

E.aplicar()

L, FRENTE = 40, 20
LIN, COL = slice(14, 26), slice(14, 28)
COR = {0: E.AZUL, 1: E.VERMELHO, 2: E.PRETO}
CASOS = [(1.5, 0.0, r'(a) $b=1{,}5$, sem buracos'),
         (1.8, 0.0, r'(b) $b=1{,}8$, sem buracos'),
         (1.5, 0.12, r'(c) $b=1{,}5$, $p=0{,}12$')]


def inicial(p, semente=9):
    g = np.ones((L, L), int)
    g[:, :FRENTE] = 0
    if p > 0:
        g[np.random.default_rng(semente).random((L, L)) < p] = 2
    return g


def desenhar(ax, g, mudou):
    w = g[LIN, COL]; m = mudou[LIN, COL]
    for (r, c), v in np.ndenumerate(w):
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=COR[v], edgecolor='white', lw=0.5))
        if m[r, c]:
            ax.add_patch(Rectangle((c + 0.08, r + 0.08), 0.84, 0.84, fill=False,
                                   edgecolor='#ffd400', lw=1.3, zorder=5))
    ax.set_xlim(0, w.shape[1]); ax.set_ylim(w.shape[0], 0)
    ax.set_aspect('equal'); ax.axis('off')


def main():
    fig, axs = plt.subplots(3, 4, figsize=(E.LARGURA, 10.6 * E.CM))
    for lin, (b, p, tit) in enumerate(CASOS):
        g = inicial(p)
        mudou = np.zeros_like(g, bool)
        avancos = recuos = 0
        for t in range(4):
            if t > 0:
                novo, *_ = passo_racional(g, 1.0, 0.0, b, 0.0)
                mudou = novo != g
                avancos += int(((g == 1) & (novo == 0))[LIN, COL].sum())
                recuos += int(((g == 0) & (novo == 1))[LIN, COL].sum())
                g = novo
            desenhar(axs[lin, t], g, mudou)
            axs[lin, t].set_title(rf'$t={t}$', fontsize=E.TAM_NUMERO, pad=2)
        axs[lin, 0].text(-0.06, 0.5, tit, transform=axs[lin, 0].transAxes, rotation=90,
                         ha='right', va='center', fontsize=E.TAM_NUMERO)
        print(f'  {tit}: avanços {avancos}, recuos {recuos} na janela')
        if p == 0 and b < 5 / 3:
            assert recuos == 0 and avancos == 3 * 12
        if p == 0 and b > 5 / 3:
            assert recuos == 0 and avancos == 0
        if p > 0:
            assert recuos > 0
    E.salvar(fig, 'regimes_frente')


if __name__ == '__main__':
    main()
