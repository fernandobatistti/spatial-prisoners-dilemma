"""
Figura 2.10 — os três tipos de comparação de ganhos e o exemplo do epsilon
(comparacoes_ganhos.pdf).

Cada painel mostra um trecho 3 x 5 da rede. O sítio focal i fica no centro (contorno preto
grosso = sua vizinhança de Moore). Os dois sítios comparados ficam à esquerda e à direita de
i; cada um acumula ganho apenas na própria vizinhança (contornos laranja e verde). As
contagens k, m, d escritas na figura são CALCULADAS a partir da configuração desenhada, e o
script para com erro se não coincidirem com as desejadas.
Nenhuma simulação: roda em segundos.
"""
import matplotlib.patches as patches

import estilo as E

E.aplicar()

C, D = 0, 1
LARANJA = "#ff00ffff"      # vizinhança do sítio da esquerda
VERDE = "#00ff00"        # vizinhança do sítio da direita
NL, NC = 3, 5            # trecho 3 x 5; foco em (1, 2); comparados em (1, 1) e (1, 3)
FOCO, ESQ, DIR = (1, 2), (1, 1), (1, 3)

# Configurações (linha por linha, C ou D). Os sítios fora da vizinhança de ESQ e DIR não
# existem no trecho: as duas vizinhanças cobrem as 15 células.
PAINEIS = [
    dict(titulo=r'(a) Cooperador $\times$ cooperador',
         grade=['CCDDD',
                'CCCCC',
                'DDCDD'],
         rotulos=(r'$C_1$', r'$C_2$')),
    dict(titulo=r'(b) Desertor $\times$ desertor',
         grade=['CDDDD',
                'DDDDD',
                'CDCCD'],
         rotulos=(r'$D_1$', r'$D_2$')),
    dict(titulo=r'(c) Cooperador $\times$ desertor',
         grade=['CCCCD',
                'CCDDD',
                'DDDDC'],
         rotulos=(r'$C_1$', r'$D_2$')),
    dict(titulo=r'(d) O exemplo de $\epsilon$, com $b=1{,}65$',
         grade=['CCDCD',
                'CCDDC',
                'CDCDD'],
         rotulos=(r'$C_1$', r'$D_2$')),
]


def ler(grade):
    return [[C if ch == 'C' else D for ch in lin] for lin in grade]


def contar(g, sitio):
    """(n. de vizinhos C, n. de vizinhos D) do sítio, dentro do trecho."""
    r0, c0 = sitio
    nc = nd = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            r, c = r0 + dr, c0 + dc
            assert 0 <= r < NL and 0 <= c < NC, 'vizinhança fora do trecho'
            if g[r][c] == C:
                nc += 1
            else:
                nd += 1
    return nc, nd


def texto_ganho(g, sitio, nome, linha):
    """linha=1 e mesmo tipo do outro sítio -> símbolos com linha (k', m', d')."""
    nc, nd = contar(g, sitio)
    if g[sitio[0]][sitio[1]] == C:
        sim = 'k' if linha == 0 else "k^\\prime"
        return rf"$\Pi_{{{nome}}}={sim}={nc}$", (nc, nd)
    sim = ('m', 'd') if linha == 0 else ("m^\\prime", "d^\\prime")
    return (rf"$\Pi_{{{nome}}}={sim[0]}\,b+{sim[1]}\,\epsilon"
            rf"={nc}\,b+{nd}\,\epsilon$"), (nc, nd)


def caixa(ax, r, c, cor, recuo, lw, ls='-'):
    """Contorno da vizinhança 3 x 3 centrada em (r, c); y cresce para baixo."""
    x0, y0 = c - 1 + recuo, r - 1 + recuo
    ax.add_patch(patches.Rectangle((x0, y0), 3 - 2 * recuo, 3 - 2 * recuo, fill=False,
                                   edgecolor=cor, lw=lw, ls=ls, zorder=4))


fig, axs = E.figura(2, 2, altura=9.0)
for ax, P in zip(axs.ravel(), PAINEIS):
    g = ler(P['grade'])
    for r in range(NL):
        for c in range(NC):
            destaque = (r, c) in (ESQ, DIR)
            if g[r][c] == C:
                cor = E.COOPERADOR if destaque else E.AZUL_CLARO
            else:
                cor = E.DESERTOR if destaque else E.VERMELHO_CLARO
            ax.add_patch(patches.Rectangle((c, r), 1, 1, facecolor=cor,
                                           edgecolor='white', lw=0.8, zorder=1))
    # rótulos dos sítios
    ax.text(FOCO[1] + 0.5, FOCO[0] + 0.5, r'$i$', ha='center', va='center',
            fontsize=E.TAM_ROTULO, zorder=5)
    for (r, c), rot in zip((ESQ, DIR), P['rotulos']):
        ax.text(c + 0.5, r + 0.5, rot, ha='center', va='center', color='white',
                fontsize=E.TAM_ROTULO, zorder=5)
    # vizinhanças: foco (preto), esquerda (laranja), direita (verde)
    caixa(ax, *FOCO, E.PRETO, 0.0, 1.8)
    caixa(ax, *ESQ, LARANJA, 0.09, 1.3, (0, (3, 1.5)))
    caixa(ax, *DIR, VERDE, 0.17, 1.3, (0, (3, 1.5)))
    ax.set_xlim(-0.05, NC + 0.05)
    ax.set_ylim(NL + 1.55, -0.05)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(P['titulo'], fontsize=E.TAM_ROTULO, pad=3)

    t1, n1 = texto_ganho(g, ESQ, P['rotulos'][0].strip('$'), 0)
    mesmo = g[ESQ[0]][ESQ[1]] == g[DIR[0]][DIR[1]]
    t2, n2 = texto_ganho(g, DIR, P['rotulos'][1].strip('$'), 1 if mesmo else 0)
    P['contagens'] = (n1, n2)
    ax.text(0.0, NL + 0.25, t1, ha='left', va='top', fontsize=E.TAM_ANOTACAO, color=LARANJA)
    ax.text(0.0, NL + 0.65, t2, ha='left', va='top', fontsize=E.TAM_ANOTACAO, color=VERDE)
    P['ax'] = ax

# conclusões, conferindo as contagens desenhadas
(a, b_, c_, d_) = PAINEIS
assert a['contagens'] == ((5, 3), (3, 5)), a['contagens']
assert b_['contagens'] == ((3, 5), (2, 6)), b_['contagens']
assert c_['contagens'] == ((4, 4), (3, 5)), c_['contagens']
assert d_['contagens'] == ((5, 3), (3, 5)), d_['contagens']
CONCL = [
    r'$C_1$ vence: $k>k^\prime$, para qualquer $b$',
    r'$D_1$ vence: $m>m^\prime$, para qualquer $b$',
    r'$C_1$ vence se $4>3\,b$, isto é, se $b<4/3$',
    r'$C_1$ vence se $4{,}95+5\,\epsilon<5$, isto é, se $\epsilon<0{,}01$',
]
for P, txt in zip(PAINEIS, CONCL):
    P['ax'].text(0.0, NL + 1.1, txt, ha='left', va='top', fontsize=E.TAM_ANOTACAO)

E.salvar(fig, 'comparacoes_ganhos')
