"""
Figuras A.1 a A.5 — Apêndice A.7 (percolação).

    A.1  redes_complementares.pdf      caminho ocupado de von Neumann x barreira vazia de Moore
    A.2  dimensao_escala.pdf           segmento, quadrado e cubo, originais e ampliados por 2
    A.3  fractais_deterministicos.pdf  construção e autossimilaridade de Koch e Sierpinski
    A.4  massa_raio.pdf                aglomerado no limiar com discos; <M(r)> contra r
    A.5  massa_tamanho.pdf             massa do maior aglomerado contra L e ajuste de d_f

A A.1 confere por busca em largura que os caminhos desenhados existem e que, em cada
painel, existe exatamente um dos dois cruzamentos. A A.4 usa o cache da Figura 2.20
(percolacao_xi.json), gerado por fig_2_17_21_percolacao.py, e imprime as razões
<M(2r)>/<M(r)>. A A.5 refaz a verificação numérica do Apêndice A.7.2 (mesma semente e mesmo
procedimento de verificacoes_apendices.py, seção A7) e guarda o resultado em
percolacao_df.json.
"""
import json
import os
from collections import deque

import numpy as np
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from scipy.ndimage import label

import estilo as E

E.aplicar()

VN = [(-1, 0), (1, 0), (0, -1), (0, 1)]
MO = VN + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
S8 = np.ones((3, 3), int)
OCUPADO = '#c8c8c8'


# ==============================================================================
# A.1 — redes complementares
# ==============================================================================
def caminho(m, viz, inicio, fim):
    """Menor caminho (BFS) por sítios True de m, de qualquer sítio em 'inicio' a qualquer
    sítio em 'fim' (listas de células). Devolve a lista de células ou None."""
    L = m.shape[0]
    alvo = set(fim)
    pai = {c: None for c in inicio if m[c]}
    fila = deque(pai)
    while fila:
        c = fila.popleft()
        if c in alvo:
            seq = []
            while c is not None:
                seq.append(c); c = pai[c]
            return seq[::-1]
        for dr, dc in viz:
            v = (c[0] + dr, c[1] + dc)
            if 0 <= v[0] < L and 0 <= v[1] < L and m[v] and v not in pai:
                pai[v] = c; fila.append(v)
    return None


def cruzamentos(occ):
    L = occ.shape[0]
    topo = [(0, j) for j in range(L)]; base = [(L - 1, j) for j in range(L)]
    esq = [(i, 0) for i in range(L)]; dir_ = [(i, L - 1) for i in range(L)]
    return caminho(occ, VN, topo, base), caminho(~occ, MO, esq, dir_)


def desenhar_rede(ax, occ, cam=None, cor=None):
    L = occ.shape[0]
    for i in range(L):
        for j in range(L):
            ax.add_patch(patches.Rectangle((j, i), 1, 1, facecolor=OCUPADO if occ[i, j] else E.BURACO,
                                           edgecolor='white', lw=0.4))
    if cam:
        ys = [c[0] + 0.5 for c in cam]; xs = [c[1] + 0.5 for c in cam]
        ax.plot(xs, ys, color=cor, lw=1.8, solid_capstyle='round', zorder=5)
        ax.plot(xs, ys, 'o', color=cor, ms=2.6, zorder=6)
    ax.set_xlim(-0.05, L + 0.05); ax.set_ylim(L + 0.05, -0.05)
    ax.set_aspect('equal'); ax.axis('off')


def fig_complementares(L=11, q=0.6):
    g = np.random.default_rng(3)
    A = B = None
    while A is None or B is None:
        occ = g.random((L, L)) < q
        cv, cm = cruzamentos(occ)
        assert (cv is None) != (cm is None), 'teorema violado?'
        if cv is not None and A is None:
            A = (occ, cv)
        if cm is not None and B is None:
            B = (occ, cm)
    fig = plt.figure(figsize=(E.LARGURA, 5.6 * E.CM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.75])
    ax = fig.add_subplot(gs[0])
    desenhar_rede(ax, A[0], A[1], E.AZUL)
    ax.set_title('(a) Ocupados cruzam de cima a baixo', fontsize=E.TAM_NUMERO)
    ax = fig.add_subplot(gs[1])
    desenhar_rede(ax, B[0], B[1], E.VERMELHO)
    ax.set_title('(b) Vazios cruzam da esquerda à direita', fontsize=E.TAM_NUMERO)
    # (c) detalhe 2x2: a fresta diagonal
    ax = fig.add_subplot(gs[2])
    occ = np.array([[True, False], [False, True]])
    desenhar_rede(ax, occ)
    ax.plot([0.5, 1.5], [1.5, 0.5], color=E.VERMELHO, lw=1.8, zorder=5)
    ax.plot([0.5, 1.5], [0.5, 1.5], color=E.AZUL, lw=1.4, ls=(0, (2, 1.5)), zorder=5)
    ax.text(1.0, 1.0, r'$\times$', color=E.AZUL, ha='center', va='center',
            fontsize=12, zorder=7, bbox=dict(fc='white', ec='none', pad=0.3))
    ax.set_title('(c) A fresta diagonal', fontsize=E.TAM_NUMERO)
    ax.set_ylim(3.3, -0.05)
    ax.text(1.0, 2.15, 'vazios (Moore):\npasso diagonal permitido', color=E.VERMELHO,
            ha='center', va='top', fontsize=E.TAM_ANOTACAO)
    ax.text(1.0, 2.85, 'ocupados (von Neumann):\npasso diagonal proibido', color=E.AZUL,
            ha='center', va='top', fontsize=E.TAM_ANOTACAO)
    E.salvar(fig, 'redes_complementares')


# ==============================================================================
# A.2 a A.5 — dimensão fractal (Apêndice A.7.2)
# ==============================================================================
SQ3 = np.sqrt(3)
OX, OY = 0.45, 0.35                         # projeção oblíqua do eixo de profundidade
TONS = {E.AZUL: (E.AZUL, E.AZUL_MEDIO, E.AZUL_CLARO),
        E.VERMELHO: (E.VERMELHO, E.VERMELHO_MEDIO, E.VERMELHO_CLARO)}
COPIAS = (E.AZUL, E.VERMELHO)


def _seta(ax, x0, x1, y, txt):
    ax.annotate('', xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle='-|>', color=E.PRETO, lw=0.9, mutation_scale=9))
    ax.text((x0 + x1) / 2, y + 0.12, txt, ha='center', va='bottom', fontsize=E.TAM_NUMERO)


def _legenda(ax, x, y, txt):
    ax.text(x, y, txt, ha='center', va='top', fontsize=E.TAM_NUMERO)


def _cubo(ax, x0, y0, n, cor_de):
    """Cubo de aresta n (em cubos unitários) com canto frontal inferior esquerdo em (x0, y0);
    cor_de(i, j, k) dá a cor-base do cubo unitário (i, j, k). Desenha só as faces visíveis."""
    P = lambda x, y, z: (x0 + x + OX * z, y0 + y + OY * z)
    for k in range(n):                                     # faces de trás para a frente
        for i in range(n):
            for j in range(n):
                f, t, l = TONS[cor_de(i, j, k)]
                if k == 0:
                    ax.add_patch(patches.Polygon([P(i, j, 0), P(i + 1, j, 0), P(i + 1, j + 1, 0),
                                                  P(i, j + 1, 0)], facecolor=f, ec='white', lw=0.8))
                if j == n - 1:
                    ax.add_patch(patches.Polygon([P(i, n, k), P(i + 1, n, k), P(i + 1, n, k + 1),
                                                  P(i, n, k + 1)], facecolor=t, ec='white', lw=0.8))
                if i == n - 1:
                    ax.add_patch(patches.Polygon([P(n, j, k), P(n, j, k + 1), P(n, j + 1, k + 1),
                                                  P(n, j + 1, k)], facecolor=l, ec='white', lw=0.8))


def _linhas(X0, X1, faixas, escala, titulo=0.32, folga=0.18, topo=0.0):
    """Figura com uma linha de desenho por faixa, todas na mesma escala (mesmas unidades por
    centímetro). faixas = [(ymin, ymax), ...] em unidades do desenho; escala em cm por
    unidade; reserva-se 'titulo' acima de cada faixa para o título da linha e 'folga' entre
    as linhas. A largura da figura é (X1 - X0) * escala."""
    s = escala * E.CM                                      # polegadas por unidade
    W = (X1 - X0) * s
    alturas = [(y1 - y0) + titulo for y0, y1 in faixas]
    H = (sum(alturas) + folga * (len(faixas) - 1) + topo) * s
    fig = plt.figure(figsize=(W, H))
    fig.set_layout_engine('none')
    axs, y = [], H - topo * s
    for (y0, y1), h in zip(faixas, alturas):
        y -= h * s
        ax = fig.add_axes([0, y / H, 1, h * s / H])
        ax.set_xlim(X0, X1); ax.set_ylim(y0, y1 + titulo)
        ax.axis('off')
        axs.append(ax)
        y -= folga * s
    return fig, axs


def _titulo(ax, x, txt):
    ax.text(x, ax.get_ylim()[1], txt, ha='left', va='top', fontsize=E.TAM_ROTULO)


def fig_escala_euclidiana():
    """A.2: segmento, quadrado e cubo, à esquerda no tamanho original e à direita ampliados
    por 2, na mesma escala; as cópias do original aparecem em cores alternadas."""
    X0, X1 = -0.5, 5.85
    xa, xb = 0.0, 2.8                                      # início do original e do ampliado
    alto_cubo = 2 + 2 * OY
    fig, axs = _linhas(X0, X1, [(-0.45, 0.1), (-0.45, 2.0), (-0.45, alto_cubo)], escala=1.75,
                       titulo=0.45, folga=0.12, topo=0.4)
    H = fig.get_figheight()
    for x, txt in ((xa + 0.5, 'Objeto original'), (xb + 1.0, r'Ampliado por $\Lambda=2$')):
        fig.text((x - X0) / (X1 - X0), 1 - 0.05 * 1.75 * E.CM / H, txt,
                 ha='center', va='top', fontsize=E.TAM_ROTULO)
    # (a) segmento
    ax = axs[0]
    ax.plot([xa, xa + 1], [0, 0], color=E.AZUL, lw=3.2, solid_capstyle='butt')
    for i in range(2):
        ax.plot([xb + i, xb + i + 1], [0, 0], color=COPIAS[i], lw=3.2, solid_capstyle='butt')
    _seta(ax, 1.3, 2.5, 0.0, r'$\Lambda=2$')
    _legenda(ax, xa + 0.5, -0.15, r'massa $\mathcal{M}$')
    _legenda(ax, xb + 1.0, -0.15, r'massa $2\,\mathcal{M}=2^{1}\mathcal{M}$')
    _titulo(ax, X0, r'(a) Segmento: $D=1$')
    # (b) quadrado
    ax = axs[1]
    ax.add_patch(patches.Rectangle((xa, 0), 1, 1, facecolor=E.AZUL, ec='white', lw=0.8))
    for i in range(2):
        for j in range(2):
            ax.add_patch(patches.Rectangle((xb + i, j), 1, 1, facecolor=COPIAS[(i + j) % 2],
                                           ec='white', lw=0.8))
    _seta(ax, 1.3, 2.5, 0.5, r'$\Lambda=2$')
    _legenda(ax, xa + 0.5, -0.15, r'massa $\mathcal{M}$')
    _legenda(ax, xb + 1.0, -0.15, r'massa $4\,\mathcal{M}=2^{2}\mathcal{M}$')
    _titulo(ax, X0, r'(b) Quadrado: $D=2$')
    # (c) cubo
    ax = axs[2]
    _cubo(ax, xa, 0, 1, lambda i, j, k: E.AZUL)
    _cubo(ax, xb, 0, 2, lambda i, j, k: COPIAS[(i + j + k) % 2])
    _seta(ax, 1.55, 2.6, 0.5, r'$\Lambda=2$')
    _legenda(ax, xa + 0.5, -0.15, r'massa $\mathcal{M}$')
    _legenda(ax, xb + 1.0, -0.15, r'massa $8\,\mathcal{M}=2^{3}\mathcal{M}$')
    _titulo(ax, X0, r'(c) Cubo: $D=3$')
    E.salvar(fig, 'dimensao_escala', recortar=False)


def koch(p0, p1, n):
    if n == 0:
        return [p0, p1]
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = (p1 - p0) / 3
    a, b = p0 + d, p0 + 2 * d
    rot = np.array([[0.5, -SQ3 / 2], [SQ3 / 2, 0.5]])
    c = a + rot @ d
    pts = []
    for q0, q1 in ((p0, a), (a, c), (c, b), (b, p1)):
        pts += koch(q0, q1, n - 1)[:-1]
    return pts + [p1]


def sierpinski(ax, x, y, s, n, cor):
    if n == 0:
        ax.add_patch(patches.Polygon([(x, y), (x + s, y), (x + s / 2, y + s * SQ3 / 2)],
                                     closed=True, facecolor=cor, edgecolor='none'))
        return
    h = s / 2
    sierpinski(ax, x, y, h, n - 1, cor)
    sierpinski(ax, x + h, y, h, n - 1, cor)
    sierpinski(ax, x + h / 2, y + h * SQ3 / 2, h, n - 1, cor)


def fig_fractais():
    """A.3: construção da curva de Koch e do triângulo de Sierpinski (gerações 0 a 3) e a
    autossimilaridade: ampliado por Lambda, o objeto contém N cópias de si mesmo."""
    X0, X1 = -0.25, 5.65
    fig, axs = _linhas(X0, X1, [(-0.75, 0.32), (-0.3, 0.9), (-0.75, SQ3 / 2), (-0.3, SQ3)],
                       escala=2.25, folga=0.12)
    xs_ger = [0.0, 1.5, 3.0, 4.5]
    lado = {1: '1/3', 2: '1/9', 3: '1/27'}
    # (a) construção da curva de Koch
    ax = axs[0]
    for n, x in enumerate(xs_ger):
        p = np.array(koch((x, 0), (x + 1, 0), n))
        ax.plot(p[:, 0], p[:, 1], color=E.AZUL, lw=0.9)
        _legenda(ax, x + 0.5, -0.08, rf'$n={n}$' '\n' + (rf'${4**n}$ segmentos' '\n' rf'de lado ${lado[n]}$'
                                                          if n else r'$1$ segmento' '\n' r'de lado $1$'))
    _titulo(ax, X0, r'(a) Curva de Koch: cada segmento dá lugar a $4$ segmentos com'
            r' $1/3$ do comprimento')
    # (b) autossimilaridade da curva de Koch
    ax = axs[1]
    xa, xb = 0.0, 2.3
    p = np.array(koch((xa, 0), (xa + 1, 0), 5))
    ax.plot(p[:, 0], p[:, 1], color=E.AZUL, lw=0.7)
    p = np.array(koch((xb, 0), (xb + 3, 0), 6))
    n4 = (len(p) - 1) // 4
    for k in range(4):
        q = p[k * n4:(k + 1) * n4 + 1]
        ax.plot(q[:, 0], q[:, 1], color=COPIAS[k % 2], lw=0.7)
    _seta(ax, 1.25, 2.1, 0.12, r'$\Lambda=3$')
    _legenda(ax, xa + 0.5, -0.1, r'massa $\mathcal{M}$')
    _legenda(ax, xb + 1.5, -0.1, r'$4$ cópias: massa $4\,\mathcal{M}$')
    _titulo(ax, X0, r'(b) Curva de Koch ampliada por $\Lambda=3$: $\mathcal{N}=4$ cópias, '
            r'$D_s=\ln4/\ln3\approx1{,}262$')
    # (c) construção do triângulo de Sierpinski
    ax = axs[2]
    lado = {1: '1/2', 2: '1/4', 3: '1/8'}
    for n, x in enumerate(xs_ger):
        sierpinski(ax, x, 0, 1, n, E.AZUL)
        _legenda(ax, x + 0.5, -0.08, rf'$n={n}$' '\n' + (rf'${3**n}$ triângulos' '\n' rf'de lado ${lado[n]}$'
                                                          if n else r'$1$ triângulo' '\n' r'de lado $1$'))
    _titulo(ax, X0, r'(c) Triângulo de Sierpinski: cada triângulo dá lugar a $3$'
            r' triângulos com $1/2$ do lado')
    # (d) autossimilaridade do triângulo de Sierpinski
    ax = axs[3]
    xa, xb = 0.0, 2.3
    sierpinski(ax, xa, 0, 1, 5, E.AZUL)
    for (dx, dy), cor in zip(((0, 0), (1, 0), (0.5, SQ3 / 2)), (E.AZUL, E.VERMELHO, E.PRETO)):
        sierpinski(ax, xb + dx, dy, 1, 5, cor)
    _seta(ax, 1.25, 2.1, 0.4, r'$\Lambda=2$')
    _legenda(ax, xa + 0.5, -0.1, r'massa $\mathcal{M}$')
    _legenda(ax, xb + 1.0, -0.1, r'$3$ cópias: massa $3\,\mathcal{M}$')
    _titulo(ax, X0, r'(d) Triângulo de Sierpinski ampliado por $\Lambda=2$: $\mathcal{N}=3$'
            r' cópias, $D_s=\ln3/\ln2\approx1{,}585$')
    E.salvar(fig, 'fractais_deterministicos', recortar=False)


def _aglomerado_central(L=257, semente=5):
    g = np.random.default_rng(semente)
    while True:
        occ = g.random((L, L)) >= 0.592746
        lab, _ = label(occ, structure=S8)
        t = np.bincount(lab.ravel()); t[0] = 0
        c = L // 2
        if lab[c, c] == t.argmax():
            return occ, lab == lab[c, c], c


def _M_medio(r0):
    """<M(r)> no limiar, interpolado (log-log) dos dados da Figura 2.20."""
    dx = json.load(open(os.path.join(E.AQUI, 'percolacao_xi.json')))
    rr = np.array(dx['r'], float)
    lM = np.log(np.array(dx['0.0']) * np.pi * rr**2)
    return rr, np.exp(lM), np.exp(np.interp(np.log(r0), np.log(rr), lM))


def fig_massa_raio():
    """A.4: (a) maior aglomerado no limiar com discos de raio r = 16, 32, 64;
    (b) <M(r)> contra r, com as razões <M(2r)>/<M(r)>."""
    fig, axs = E.figura(1, 2, altura=8.2, gridspec_kw=dict(width_ratios=[1, 1.08]))
    ax = axs[0]
    occ, aglo, c = _aglomerado_central()
    L = occ.shape[0]
    img = np.ones((L, L, 3))
    img[occ] = [0.82, 0.82, 0.82]
    img[aglo] = [1.0, 0.0, 0.0]
    ax.imshow(img, interpolation='none')
    yy, xx = np.mgrid[0:L, 0:L]
    linhas = []
    for r in (16, 32, 64):
        ax.add_patch(patches.Circle((c, c), r, fill=False, edgecolor=E.AZUL, lw=1.0))
        M = int((aglo & ((yy - c) ** 2 + (xx - c) ** 2 <= r * r)).sum())
        ax.text(c, c - r - 1.5, rf'${r}$', color=E.AZUL, fontsize=E.TAM_ANOTACAO,
                ha='center', va='bottom', bbox=dict(fc='white', ec='none', pad=0.15, alpha=0.9))
        linhas.append(rf'$r={r}$: $M={M}$')
        print(f'  disco r={r}: M={M}')
    ax.text(L - 4, L - 4, '\n'.join(linhas), color=E.AZUL, fontsize=E.TAM_ANOTACAO,
            ha='right', va='bottom', bbox=dict(fc='white', ec=E.AZUL, lw=0.5, pad=2.0))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(r'(a) Massa contida no raio $r$', fontsize=E.TAM_NUMERO)
    ax = axs[1]
    rr, M, _ = _M_medio(16)
    ax.loglog(rr, M, 'o', color=E.CINZA_MEDIO, ms=3, label='simulação')
    rs = np.array([16, 32, 64, 128])
    Ms = np.array([_M_medio(r)[2] for r in rs])
    ax.loglog(rs, Ms, 'o', color=E.AZUL, ms=4.2, zorder=4, label=r'$r=16,\,32,\,64,\,128$')
    x = np.array([2, 500])
    k = Ms[0] / 16 ** (91 / 48)
    ax.loglog(x, k * x ** (91 / 48), '--', color=E.PRETO, lw=0.9,
              label=r'$\propto r^{91/48}$')
    for r0, a, b in zip(rs[:-1], Ms[:-1], Ms[1:]):
        ax.plot([r0, 2 * r0], [a, a], color=E.AZUL, lw=0.6)
        ax.annotate('', xy=(2 * r0, b), xytext=(2 * r0, a),
                    arrowprops=dict(arrowstyle='-|>', color=E.AZUL, lw=0.6, mutation_scale=6))
        ax.text(2 * r0 * 1.08, np.sqrt(a * b), rf'$\times{E.num(b / a, 2)}$', color=E.AZUL,
                ha='left', va='center', fontsize=E.TAM_ANOTACAO)
        print(f'  <M({2*r0})>/<M({r0})> = {b / a:.3f}')
    ax.set_xlim(1.6, 520); ax.set_ylim(5, 1e6)
    ax.set_xlabel(r'Raio $r$')
    ax.set_ylabel(r'Massa média $\langle M(r)\rangle$')
    ax.set_title(r'(b) Dobrando $r$, a massa é multiplicada por $\approx2^{91/48}\approx3{,}72$',
                 fontsize=E.TAM_NUMERO)
    ax.legend(loc='upper left'); ax.grid(ls=':', which='major')
    E.salvar(fig, 'massa_raio')


PARAM_DF = dict(Ls=[32, 64, 128, 256, 512], n=[200, 200, 200, 60, 60], semente=1)


def dados_df():
    arq = os.path.join(E.AQUI, 'percolacao_df.json')
    res = E.cache_valido(arq, PARAM_DF)
    if res is not None:
        return res
    print('  medindo a massa do maior aglomerado (alguns minutos)...')
    g = np.random.default_rng(PARAM_DF['semente'])
    Ms = []
    for L, n in zip(PARAM_DF['Ls'], PARAM_DF['n']):
        mm = []
        for _ in range(n):
            lab, _ = label(g.random((L, L)) >= 0.592746, structure=S8)
            t = np.bincount(lab.ravel()); t[0] = 0
            mm.append(t.max())
        Ms.append(float(np.mean(mm)))
    res = {'M': Ms}
    E.gravar_cache(arq, PARAM_DF, res)
    return res


def fig_massa_tamanho():
    """A.5: massa média do maior aglomerado no limiar contra o lado L da rede."""
    fig, ax = E.figura(1, 1, altura=6.2, largura=0.62)
    res = dados_df()
    Ls = np.array(PARAM_DF['Ls']); Ms = np.array(res['M'])
    a, b = np.polyfit(np.log(Ls), np.log(Ms), 1)
    ax.loglog(Ls, Ms, 'o', color=E.AZUL, ms=4, label='simulação')
    xs = np.array([25, 650])
    ax.loglog(xs, np.exp(b) * xs ** a, '--', color=E.PRETO, lw=0.9,
              label=rf'ajuste: $d_f={E.num(a, 3)}$')
    ax.set_xlabel(r'Lado da rede $L$')
    ax.set_ylabel(r'Massa do maior aglomerado $M$')
    ax.set_title(r'$M\propto L^{d_f}$; teoria: $d_f=91/48\approx1{,}896$', fontsize=E.TAM_NUMERO)
    ax.set_xticks(Ls); ax.set_xticklabels([str(L) for L in Ls])     # os cinco tamanhos; os rótulos menores se sobrepunham
    ax.tick_params(axis='x', which='minor', length=0, labelbottom=False)
    ax.legend(loc='upper left'); ax.grid(ls=':', which='major')
    E.salvar(fig, 'massa_tamanho')
    print('  M = ' + ', '.join(f'{m:.0f}' for m in Ms) + f'   d_f = {a:.3f}')


if __name__ == '__main__':
    fig_complementares()
    fig_escala_euclidiana()
    fig_fractais()
    fig_massa_raio()
    fig_massa_tamanho()
