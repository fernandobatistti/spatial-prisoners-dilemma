"""
Apêndice A.11.3.1: o território médio contra a fração de buracos, uma curva por tamanho de rede,
em b = 1,07, e os cruzamentos entre tamanhos consecutivos (a cota inferior do limiar dinâmico).

    python fig_A_territorio_cruzamento.py      # segundos; lê os dados do experimento do limiar

Usa as funções de fig_5_01_03_limiar_dinamico.py (carregar e cruzamento), as mesmas que dão os
pontos azuis da Fig. 5.2.
"""
import os

import numpy as np

import estilo as E

E.aplicar()
AQUI = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(AQUI, 'fig_5_01_03_limiar_dinamico.py'), encoding='utf-8').read()
A = {'__file__': os.path.join(AQUI, 'fig_5_01_03_limiar_dinamico.py'), '__name__': 'A'}
exec(compile(src.split('if __name__ == "__main__":')[0], 'fig_5_01_03', 'exec'), A)

b = 1.07
d = A['carregar'](A['PASTA'])[b]
ps, Ls = np.array(d['ps']), d['Ls']
T = {L: np.array([np.mean(d['frac'][(L, p)]) for p in ps]) for L in Ls}
cores, marcas = E.cores_tamanhos(Ls), E.marcas_tamanhos(Ls)
cruz = []
for L1, L2 in zip(Ls[:-1], Ls[1:]):
    c = A['cruzamento'](list(ps), list(T[L1]), list(T[L2]))
    yc = float(np.interp(c, ps, T[L2]))
    cruz.append((L1, L2, c, yc))
    print(f'  cruzamento ({L1}, {L2}): p = {c:.4f}, território {yc:.3f}')

fig, axs = E.figura(1, 2, altura=6.0)
for k, ax in enumerate(axs):
    for L in Ls:
        ax.plot(ps, T[L], marker=marcas[L], color=cores[L], ms=2.6, lw=0.9, label=rf'$L={L}$')
    for L1, L2, c, yc in cruz:
        ax.plot([c], [yc], 'o', mfc='none', mec=E.PRETO, ms=6, mew=0.9, zorder=5)
    ax.set_xlabel(r'Fração de buracos $p$')
    ax.grid(ls=':')
    E.virgula(ax)
axs[0].set_ylabel(r'Território médio $\langle\mathcal{T}\rangle$')
axs[0].set_title(r'(a) toda a janela')
axs[1].set_xlim(0.305, 0.362); axs[1].set_ylim(0.23, 0.62)
axs[1].set_title(r'(b) perto dos cruzamentos')
axs[0].legend(fontsize=E.TAM_ANOTACAO, loc='upper right')
E.salvar(fig, 'territorio_cruzamento')
