"""
Figura 2.29 — Estado absorvente e fase ativa na percolação direcionada (percolacao_direcionada.pdf).

Percolação direcionada por ligações em 1+1 dimensões, o modelo mais simples da classe de
universalidade do processo de contato (Seção 2.7.1). Cada linha da rede é um instante; cada
sítio do instante t+1 tem duas ligações com sítios do instante t, abertas de forma
independente com probabilidade q (o análogo, para ligações, da fração de ocupação q da
Seção 2.4). Um sítio fica ativo no instante t+1 se pelo menos uma das suas ligações abertas
o une a um sítio ativo do instante t. O limiar é q_c^PD = 0,644700185 (Jensen, 1999).

(a) Esquema da regra, numa rede pequena: ligações abertas em traço cheio (as que transmitem
a atividade em preto) e fechadas em pontilhado; sítios ativos em preto, inativos em branco.
(b)-(d) A partir de um único sítio ativo em t = 0, abaixo, no e acima do limiar. Os três
painéis usam os mesmos números aleatórios (uma ligação aberta com q menor está aberta também
com q maior), de modo que os três aglomerados estão contidos um no outro. A semente é a
primeira, a partir de 0, em que a realização no limiar sobrevive até o fim da janela: a
figura ilustra os regimes, não mede nada. Leva menos de um segundo.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

import estilo as E

E.aplicar()

W, T = 301, 250
QC = 0.644700185
QS = [0.60, QC, 0.75]
TITULOS = [r'(b) $q=0{,}60<q_c^{\mathrm{PD}}$', r'(c) $q=q_c^{\mathrm{PD}}\approx0{,}6447$',
           r'(d) $q=0{,}75>q_c^{\mathrm{PD}}$']


def historia(q, semente, W=W, T=T):
    """Pais de i em t+1: i e i+1 se t é par; i e i-1 se t é ímpar (rede diagonal)."""
    rng = np.random.default_rng(semente)
    x = np.zeros(W, bool)
    x[W // 2] = True
    h = np.zeros((T + 1, W), bool)
    h[0] = x
    ligs = []
    for t in range(T):
        a = rng.random(W) < q                    # ligação com o pai na mesma coluna
        b = rng.random(W) < q                    # ligação com o pai na coluna vizinha
        vizinho = np.roll(x, -1) if t % 2 == 0 else np.roll(x, 1)
        ligs.append((a, b))
        x = (x & a) | (vizinho & b)
        h[t + 1] = x
    return h, ligs


def esquema(ax, q=0.65, semente=3, W=7, T=5):
    h, ligs = historia(q, semente, W, T)
    pos = lambda t, i: (i + 0.5 * (t % 2), -t)
    for t in range(T):
        a, b = ligs[t]
        for i in range(W):
            pai_b = (i + 1) % W if t % 2 == 0 else (i - 1) % W
            for pai, aberta in ((i, a[i]), (pai_b, b[i])):
                if abs(pai - i) > 1:
                    continue                    # não desenha a ligação que dá a volta no toro
                x0, y0 = pos(t, pai)
                x1, y1 = pos(t + 1, i)
                if aberta and h[t, pai]:
                    ax.plot([x0, x1], [y0, y1], color=E.PRETO, lw=1.6, zorder=1)
                elif aberta:
                    ax.plot([x0, x1], [y0, y1], color=E.CINZA, lw=0.9, zorder=1)
                else:
                    ax.plot([x0, x1], [y0, y1], color=E.CINZA, lw=0.7, ls=':', zorder=1)
    for t in range(T + 1):
        for i in range(W):
            x, y = pos(t, i)
            ax.scatter([x], [y], s=34, zorder=2, edgecolors=E.PRETO, linewidths=0.8,
                       c=E.PRETO if h[t, i] else 'white')
    ax.set_xlim(-0.6, W - 0.1)
    ax.set_ylim(-T - 0.6, 0.6)
    ax.set_yticks(-np.arange(T + 1))
    ax.set_yticklabels([str(t) for t in range(T + 1)])
    ax.set_xticks([])
    ax.set_ylabel(r'Tempo $t$')
    ax.set_title(f'(a) A regra ($q={E.num(q, 2)}$)')
    for s in ('top', 'right', 'bottom'):
        ax.spines[s].set_visible(False)


semente = next(s for s in range(1000) if historia(QC, s)[0][-1].any())
print(f'  semente escolhida: {semente}')

fig = plt.figure(figsize=(E.LARGURA, 6.6 * E.CM))
gs = fig.add_gridspec(1, 4, width_ratios=[0.85, 1, 1, 1])
esquema(fig.add_subplot(gs[0, 0]))
cmap = ListedColormap(['white', E.PRETO])
for k, (q, tit) in enumerate(zip(QS, TITULOS)):
    ax = fig.add_subplot(gs[0, k + 1])
    h, _ = historia(q, semente)
    vivos = np.where(h.any(1))[0]
    print(f'  q = {q:.4f}: atividade até t = {vivos.max()}' +
          (' (estado absorvente)' if vivos.max() < T else ' (ainda ativa no fim)'))
    ax.imshow(h, cmap=cmap, interpolation='nearest', aspect='auto', vmin=0, vmax=1)
    ax.set_title(tit)
    ax.set_xticks([])
    ax.set_xlabel('Espaço')
    if k == 0:
        ax.set_ylabel(r'Tempo $t$')
    else:
        ax.set_yticks([])
E.salvar(fig, 'percolacao_direcionada')
