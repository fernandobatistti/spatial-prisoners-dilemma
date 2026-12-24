"""
Figura D.1 — O primeiro indício: o diagrama de fases da V3 (diagrama_v3.pdf).

Lê as matrizes que o programa da V3 gravou, sem refazer nenhuma simulação:

    diagnostico/v3/Experimento_Diagrama_Fase_Mut_0.000/data/matriz_fase.npy    (mu = 0)
    diagnostico/v3/Experimento_Diagrama_Fase_Mut_0.001/data/matriz_fase.npy    (mu = 0,001)

geradas por diagnostico/v3/"Estatística - Diagrama de Fases.py" (preservado sem alterações):
L = 100, colônia inicial 9 x 9 de cooperadores no centro, vizinhança de Moore, epsilon = 0,01,
1000 passos, 50 realizações por ponto, mutação simétrica; cada ponto é a fração de
cooperadores entre os sítios ativos no instante final, média das 50 realizações. A grade é
b = linspace(1,0; 1,7; 36) por p = linspace(0; 0,43; 44), como no programa da V3.

As linhas pontilhadas marcam os limiares 4/3, 3/2 e 5/3. Sobre o painel de mu = 0 são sobrepostos os valores do limiar
dinâmico medidos no Capítulo 5 (Tabela 5.1, de resultados_verificacao/tabelas_limiar.json, gravado por tabelas_limiar.py): o
ponto é a estimativa de ponto de p*_c(b), e a barra, o intervalo sem ajuste, do cruzamento à cota p0. Até 24/12/2026, a figura
usava as estimativas de quatro tamanhos, de fig_5_01_03_limiar_dinamico.py.

Imprime, para cada linha de b da V3 com mu = 0, o p em que a fração de cooperadores cai abaixo
de 1/2 (interpolação linear), usado no texto do Apêndice D. A partir de b = 8/5, essa fração fica abaixo de 1/2 em
todos os p, e não há cruzamento.
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt

import estilo as E

E.aplicar()

V3 = os.path.join(E.AQUI, 'diagnostico', 'v3')
TABELA = os.path.join(E.AQUI, 'resultados_verificacao', 'tabelas_limiar.json')
B_VALS = np.linspace(1.0, 1.7, 36)          # a grade do programa da V3
P_VALS = np.linspace(0.00, 0.43, 44)


def carregar(mu):
    return np.load(os.path.join(V3, f'Experimento_Diagrama_Fase_Mut_{mu:.3f}', 'data', 'matriz_fase.npy'))


def fronteira(linha):
    """p em que a fração de cooperadores cai abaixo de 1/2 (nan se não cai na grade)."""
    abaixo = np.where(linha < 0.5)[0]
    if len(abaixo) == 0 or abaixo[0] == 0:
        return np.nan
    j = abaixo[0]
    p0, p1, y0, y1 = P_VALS[j - 1], P_VALS[j], linha[j - 1], linha[j]
    return p0 + (0.5 - y0) * (p1 - p0) / (y1 - y0)


m0, m1 = carregar(0.0), carregar(0.001)
if not os.path.exists(TABELA):
    raise SystemExit('[ERRO] falta resultados_verificacao/tabelas_limiar.json: rode antes  python tabelas_limiar.py')
res = {k: v for k, v in json.load(open(TABELA, encoding='utf-8'))['b'].items() if v.get('ponto') is not None}

print('  V3, mu = 0: p em que a fração de cooperadores cai abaixo de 1/2')
fr = np.array([fronteira(l) for l in m0])
for b, p in zip(B_VALS, fr):
    print(f'    b = {b:.3f}: p = {p:.3f}' if np.isfinite(p) else f'    b = {b:.3f}: sem cruzamento na grade')
for a, z, rot in ((1.0, 4 / 3, 'b < 4/3'), (4 / 3, 3 / 2, '4/3 < b < 3/2'), (3 / 2, 8 / 5, '3/2 < b < 8/5')):
    s = (B_VALS > a + 1e-9) & (B_VALS < z - 1e-9) & np.isfinite(fr)
    print(f'    média em {rot}: {np.mean(fr[s]):.3f} ({s.sum()} linhas)')
print('  limiar dinâmico do Capítulo 5 nos mesmos intervalos:')
for k, v in res.items():
    print(f'    b = {float(k):.3f}: p*_c = {v["ponto"]:.4f} (sete tamanhos)' if v['Ls'][-1] == 3201 else
          f'    b = {float(k):.3f}: p*_c = {v["ponto"]:.4f} (L até {v["Ls"][-1]})')
for a, z, rot in ((1.0, 4 / 3, 'b < 4/3'), (4 / 3, 3 / 2, '4/3 < b < 3/2'), (3 / 2, 8 / 5, '3/2 < b < 8/5')):
    q = [v['ponto'] for k, v in res.items() if a < float(k) < z]
    print(f'    {rot}: de {min(q):.3f} a {max(q):.3f}')

fig, axs = E.figura(1, 2, altura=7.6)
for ax, m, titulo in ((axs[0], m0, r'(a) $\taxamut=0$'), (axs[1], m1, r'(b) $\taxamut=0{,}001$')):
    dp, db = P_VALS[1] - P_VALS[0], B_VALS[1] - B_VALS[0]
    im = ax.imshow(m, origin='lower', aspect='auto', cmap='viridis', vmin=0, vmax=1,
                   extent=[P_VALS[0] - dp / 2, P_VALS[-1] + dp / 2, B_VALS[0] - db / 2, B_VALS[-1] + db / 2])
    ax.set_title(titulo.replace(r'\taxamut', r'\mu'))
    for bk, rot in ((4 / 3, '4/3'), (3 / 2, '3/2'), (5 / 3, '5/3')):     # limiares que movem p*_c
        ax.axhline(bk, color='white', ls=':', lw=0.8, zorder=3)
        ax.text(P_VALS[-1] + dp / 2 - 0.004, bk + 0.006, f'${rot}$', color='white', ha='right',
                va='bottom', fontsize=E.TAM_ANOTACAO, zorder=4)
    ax.set_xlabel(r'Fração de buracos $p$')
    E.virgula(ax)
axs[0].set_ylabel(r'Tentação $b$')
for k, v in res.items():
    b, pc = float(k), v['ponto']
    lo, hi = v['cruzamento_final'], v['cota']
    axs[0].errorbar([pc], [b], xerr=[[pc - lo], [hi - pc]], fmt='o', ms=3.2,
                    color='white', mec=E.PRETO, mew=0.6, ecolor='white', elinewidth=1.0, capsize=1.5,
                    zorder=5)
axs[0].plot([], [], 'o', color='white', mec=E.PRETO, ms=3.2, label=r'$p_c^*(b)$, Capítulo 5')
axs[0].legend(loc='lower left', fontsize=E.TAM_ANOTACAO, framealpha=0.9)
cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02)
cb.set_label('Fração de cooperadores em $t=1000$')
E.virgula(cb.ax, eixos='y')
E.salvar(fig, 'diagrama_v3')
