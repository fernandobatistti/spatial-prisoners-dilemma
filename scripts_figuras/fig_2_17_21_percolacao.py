"""
Figuras 2.17 a 2.21 — percolação de sítios.

    2.17  conectividade.pdf           a mesma configuração com conectividade de von Neumann e de Moore,
                                      com as massas dos aglomerados finitos (exemplo de chi)
    2.18  aglomerados_moore.pdf       maior aglomerado de Moore abaixo, no e acima do limiar
    2.19  parametro_ordem.pdf         P_inf em 0 <= q <= 1 e, perto de q_c, P_inf, a massa média chi
                                      e o comprimento de correlação xi (Moore), painel 2 x 2
    2.20  comprimento_correlacao.pdf  esquema de xi e densidade M(r)/(pi r^2) do aglomerado infinito
    2.21  cruzamento_percolacao.pdf   probabilidade de cruzamento R_L (em função de p = 1 - q), von Neumann e Moore

As 2.19, 2.20 e 2.21 ficam em cache (percolacao_ordem.json, percolacao_xi.json,
percolacao_cruzamento.json; alguns minutos para recalcular cada uma). O cache guarda os
parâmetros com que foi gerado e é refeito sozinho se algum deles mudar.
"""
import os

import numpy as np
from scipy.ndimage import label

import estilo as E

E.aplicar()

S8 = np.ones((3, 3), int)                                  # Moore
S4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])           # von Neumann
VN4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
DIAG = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
SEMENTE = 7
PC = {'moore': 0.592746, 'neumann': 0.407254}              # em fração de buracos

rng = np.random.default_rng(SEMENTE)


# ==============================================================================
# 2.17 — conectividade de von Neumann x Moore, massas e chi
# ==============================================================================
def fig_conectividade(L=12, q=0.45, semente=30):
    import matplotlib.patches as patches
    g = np.random.default_rng(semente)
    occ = g.random((L, L)) < q
    lab4, n4 = label(occ, structure=S4)
    lab8, n8 = label(occ, structure=S8)
    t8 = np.bincount(lab8.ravel()); t8[0] = 0
    maior = t8.argmax()
    finitos = [int(t8[k]) for k in range(1, n8 + 1) if k != maior]
    chi = sum(m * m for m in finitos) / sum(finitos)
    fig, axs = E.figura(1, 2, altura=8.0)
    for ax, viz, tit in ((axs[0], VN4, rf'(a) von Neumann: {n4} aglomerados'),
                         (axs[1], VN4 + DIAG, rf'(b) Moore: {n8} aglomerados')):
        for i in range(L):
            for j in range(L):
                ax.add_patch(patches.Rectangle((j, i), 1, 1, facecolor='#d0d0d0' if occ[i, j]
                                               else E.BURACO, edgecolor='white', lw=0.5))
        for i in range(L):
            for j in range(L):
                if not occ[i, j]:
                    continue
                for di, dj in viz:
                    a, b = i + di, j + dj
                    if 0 <= a < L and 0 <= b < L and occ[a, b] and (a, b) > (i, j):
                        diag = di != 0 and dj != 0
                        # diagonais só onde substituem um caminho ortogonal inexistente:
                        # os outros dois sítios do bloco 2x2 estão vazios
                        if diag and (occ[i, b] or occ[a, j]):
                            continue
                        ax.plot([j + 0.5, b + 0.5], [i + 0.5, a + 0.5],
                                color=E.VERMELHO if diag else E.AZUL, lw=1.5 if diag else 1.1,
                                zorder=3)
        ys, xs = np.where(occ)
        ax.plot(xs + 0.5, ys + 0.5, 'o', color=E.AZUL, ms=2.2, zorder=4)
        ax.set_xlim(-0.05, L + 0.05); ax.set_ylim(L + 0.05, -0.05)
        ax.set_aspect('equal'); ax.axis('off'); ax.set_title(tit)
    # massas dos aglomerados de Moore
    from scipy.ndimage import center_of_mass
    for k in range(1, n8 + 1):
        cells = np.argwhere(lab8 == k)
        # rótulo no sítio do aglomerado mais próximo do centro de massa
        cy, cx = cells.mean(0)
        y, x = cells[np.argmin(((cells - [cy, cx]) ** 2).sum(1))]
        cor = E.VERMELHO if k == maior else E.PRETO
        axs[1].text(x + 0.5, y + 0.5, str(int(t8[k])), ha='center', va='center',
                    fontsize=E.TAM_ANOTACAO, color=cor, zorder=6,
                    bbox=dict(fc='white', ec=cor, lw=0.5, pad=0.6, boxstyle='round,pad=0.15'))
    E.salvar(fig, 'conectividade')
    print(f'  von Neumann: {n4} aglomerados; Moore: {n8}; maior = {t8[maior]}; '
          f'finitos = {sorted(finitos, reverse=True)}; chi = {chi:.2f}')
    return dict(n4=n4, n8=n8, maior=int(t8[maior]), finitos=finitos, chi=chi)


# ==============================================================================
# 2.18 — aglomerados
# ==============================================================================
def fig_aglomerados(L=150, ps=(0.50, 0.592746, 0.66)):
    U = rng.random((L, L))
    fig, axs = E.figura(1, 3, altura=5.6)
    for ax, p in zip(axs, ps):
        occ = U >= p                                       # buraco com probabilidade p
        lab, _ = label(occ, structure=S8)
        tam = np.bincount(lab.ravel()); tam[0] = 0
        img = np.zeros((L, L, 3))
        img[occ] = [0.6, 0.6, 0.6]                         # ocupado: cinza
        img[lab == tam.argmax()] = [1.0, 0.0, 0.0]         # maior aglomerado: vermelho
        ax.imshow(img, interpolation='none')
        ax.set_xticks([]); ax.set_yticks([])
        txt = r'p_c\approx' + E.num(round(p, 4)) if abs(p - PC['moore']) < 1e-6 else E.num(p, 2)
        ax.set_title(rf'$p={txt}$')
    E.salvar(fig, 'aglomerados_moore')


# ==============================================================================
# 2.19 — parâmetro de ordem P_inf e tamanho médio chi
# ==============================================================================
# 01/12/2026: dez vezes mais realizações, o dobro de pontos em q e o comprimento de correlação xi
# (antes: n=[400, 100, 20], 26 pontos, sem xi). O cache é refeito sozinho (~5 min).
PARAM_ORDEM = dict(Ls=[32, 128, 512], n=[4000, 4000, 4000], q=[0.30, 0.55, 51], semente=11, xi=True)
PARAM_GERAL = dict(L=2000, n=100, q=[0.0, 1.0, 51], semente=12)


def dados_ordem():
    """P_inf = fração dos sítios no maior aglomerado (estimativa do aglomerado infinito);
    chi = sum_k M_k^2 / sum_k M_k, com as somas sobre os aglomerados finitos (todos menos o
    maior), isto é, a massa média do aglomerado finito ao qual pertence um sítio ocupado
    sorteado fora do maior aglomerado (média sobre as realizações);
    xi^2 = sum_k 2 Rg_k^2 M_k^2 / sum_k M_k^2, Eq. (2.32) da dissertação, sobre os mesmos
    aglomerados finitos, com as somas acumuladas sobre todas as realizações do ponto.
    Bordas abertas (Rg sem desembrulhar), conectividade de Moore."""
    arq = os.path.join(E.AQUI, 'percolacao_ordem.json')
    res = E.cache_valido(arq, PARAM_ORDEM)
    if res is not None:
        return res
    print("  calculando P_inf e chi (alguns minutos)...")
    g = np.random.default_rng(PARAM_ORDEM['semente'])
    qs = np.linspace(*PARAM_ORDEM['q'])
    res = {'q': qs.tolist()}
    for L, n in zip(PARAM_ORDEM['Ls'], PARAM_ORDEM['n']):
        P, X, XI = [], [], []
        ii, jj = np.indices((L, L))
        ii, jj = ii.ravel().astype(float), jj.ravel().astype(float)
        for q in qs:
            pp, xx = [], []
            num_xi = den_xi = 0.0
            for _ in range(n):
                lab, _ = label(g.random((L, L)) < q, structure=S8)
                r = lab.ravel()
                s = np.bincount(r)[1:]
                if len(s) == 0:
                    pp.append(0.0); xx.append(0.0); continue
                k = s.argmax()
                pp.append(s[k] / L**2)
                f = np.delete(s, k).astype(float)
                xx.append((f**2).sum() / f.sum() if f.sum() > 0 else 0.0)
                if len(f):
                    M = s.astype(float)
                    sx = np.bincount(r, weights=ii)[1:]; sy = np.bincount(r, weights=jj)[1:]
                    sxx = np.bincount(r, weights=ii * ii)[1:]; syy = np.bincount(r, weights=jj * jj)[1:]
                    rg2 = (sxx + syy) / M - (sx / M) ** 2 - (sy / M) ** 2
                    fin = np.ones(len(M), bool); fin[k] = False
                    num_xi += float((2 * rg2[fin] * M[fin] ** 2).sum())
                    den_xi += float((M[fin] ** 2).sum())
            P.append(float(np.mean(pp))); X.append(float(np.mean(xx)))
            XI.append(float(np.sqrt(num_xi / den_xi)) if den_xi > 0 else 0.0)
        res[str(L)] = {'P': P, 'chi': X, 'xi': XI}
    E.gravar_cache(arq, PARAM_ORDEM, res)
    return res


def dados_geral():
    """P_inf em toda a faixa 0 <= q <= 1, numa rede grande (visão do limite infinito)."""
    arq = os.path.join(E.AQUI, 'percolacao_geral.json')
    res = E.cache_valido(arq, PARAM_GERAL)
    if res is not None:
        return res
    g = np.random.default_rng(PARAM_GERAL['semente'])
    qs = np.linspace(*PARAM_GERAL['q']); L = PARAM_GERAL['L']; P = []
    for q in qs:
        pp = []
        for _ in range(PARAM_GERAL['n']):
            lab, _ = label(g.random((L, L)) < q, structure=S8)
            s_ = np.bincount(lab.ravel())[1:]
            pp.append(s_.max() / L**2 if len(s_) else 0.0)
        P.append(float(np.mean(pp)))
    res = {'q': qs.tolist(), 'P': P}
    E.gravar_cache(arq, PARAM_GERAL, res)
    return res


def fig_ordem():
    res = dados_ordem(); ger = dados_geral()
    qc = 1 - PC['moore']
    cores = E.cores_tamanhos(PARAM_ORDEM['Ls'])
    marcas = E.marcas_tamanhos(PARAM_ORDEM['Ls'])
    fig, axs = E.figura(2, 2, altura=10.8)
    axs = axs.ravel()
    a = axs[0]
    a.plot(ger['q'], ger['P'], '-', color=E.VERMELHO, lw=1.2,
           label=rf'$L={PARAM_GERAL["L"]}$')
    a.axvline(qc, color=E.REFERENCIA, ls='--', lw=0.8)
    a.set_xticks([0, qc, 1]); a.set_xticklabels(['$0$', '$q_c$', '$1$'])
    a.set_xlim(0, 1); a.set_ylim(-0.02, 1.02)
    a.set_xlabel(r'Fração de sítios ocupados $q$'); a.set_ylabel(r'$P_\infty$')
    a.set_title(r'(a) Visão geral'); a.grid(ls=':'); a.legend(loc='upper left')
    E.virgula(a, eixos='y')
    for L in PARAM_ORDEM['Ls']:
        for ax, ch in zip(axs[1:], ('P', 'chi', 'xi')):
            ax.plot(res['q'], res[str(L)][ch], marker=marcas[L], color=cores[L], ms=1.8,
                    lw=0.9, label=rf'$L={L}$')
    for ax, rot, tit in ((axs[1], r'$P_\infty$', r'(b) $P_\infty$ perto de $q_c$'),
                         (axs[2], r'$\chi$', r'(c) Massa média $\chi$'),
                         (axs[3], r'$\xi$', r'(d) Comprimento de correlação $\xi$')):
        ax.axvline(qc, color=E.REFERENCIA, ls='--', lw=0.8)
        ax.set_xlabel(r'Fração de sítios ocupados $q$')
        ax.set_ylabel(rot)
        ax.set_title(tit)
        ax.grid(ls=':')
        E.virgula(ax)
    axs[1].legend(loc='upper left')
    axs[2].set_yscale('log'); axs[3].set_yscale('log')
    E.salvar(fig, 'parametro_ordem')
    for L in PARAM_ORDEM['Ls']:
        X = np.array(res[str(L)]['chi']); XI = np.array(res[str(L)]['xi']); q = np.array(res['q'])
        print(f"  L={L}: pico de chi = {X.max():.1f} em q = {q[X.argmax()]:.3f}; "
              f"pico de xi = {XI.max():.2f} em q = {q[XI.argmax()]:.3f}")
    print(f"  P_inf(q=1) = {ger['P'][-1]:.3f}; P_inf(q=0,5) = {np.interp(0.5, ger['q'], ger['P']):.3f}")


# ==============================================================================
# 2.20 — comprimento de correlação
# ==============================================================================
PARAM_XI = dict(L=2048, R=400, n_redes=3, n_centros=40, dq=[0.0, 0.005, 0.01, 0.02, 0.05],
                semente=2)


def dados_xi():
    """Densidade M(r)/(pi r^2) do maior aglomerado em torno de sítios do próprio aglomerado,
    longe das bordas, para q = q_c + dq (Moore)."""
    arq = os.path.join(E.AQUI, 'percolacao_xi.json')
    res = E.cache_valido(arq, PARAM_XI)
    if res is not None:
        return res
    P = PARAM_XI; L, R = P['L'], P['R']; qc = 1 - PC['moore']
    g = np.random.default_rng(P['semente'])
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; dist = np.sqrt(yy**2 + xx**2)
    rs = np.unique(np.round(np.logspace(0.3, np.log10(R), 24)).astype(int))
    res = {'r': rs.tolist()}
    for dq in P['dq']:
        Ms = []
        for _ in range(P['n_redes']):
            lab, _ = label(g.random((L, L)) < qc + dq, structure=S8)
            t = np.bincount(lab.ravel()); t[0] = 0; big = lab == t.argmax()
            ys, xs = np.where(big[R:L - R, R:L - R])
            for i in g.choice(len(ys), P['n_centros'], replace=False):
                y, x = ys[i] + R, xs[i] + R
                d = dist[big[y - R:y + R + 1, x - R:x + R + 1]]
                Ms.append(np.histogram(d, bins=np.r_[0, rs])[0].cumsum())
        M = np.mean(Ms, 0)
        res[str(dq)] = (M / (np.pi * rs**2)).tolist()
    E.gravar_cache(arq, PARAM_XI, res)
    return res


def _sierpinski(ax, x, y, s, n, cor):
    import matplotlib.patches as patches
    if n == 0:
        ax.add_patch(patches.Polygon([(x, y), (x + s, y), (x + s / 2, y + s * np.sqrt(3) / 2)],
                                     closed=True, facecolor=cor, edgecolor='none'))
        return
    h = s / 2
    _sierpinski(ax, x, y, h, n - 1, cor)
    _sierpinski(ax, x + h, y, h, n - 1, cor)
    _sierpinski(ax, x + h / 2, y + h * np.sqrt(3) / 2, h, n - 1, cor)


def fig_xi():
    fig, axs = E.figura(1, 2, altura=6.4, gridspec_kw={'width_ratios': [1.15, 1]})
    # (a) esquema: triângulos de Sierpinski de lado xi formando uma rede regular
    a = axs[0]
    h = np.sqrt(3) / 2
    for lin in range(3):
        for col in range(4 if lin != 1 else 4):
            x0 = col + (0.5 if lin == 1 else 0.0)
            y0 = (2 - lin) * h
            _sierpinski(a, x0, y0, 1.0, 4, E.AZUL)
    nx, ny = h, 0.5                                   # normal externa ao lado direito
    d = 0.14
    a.annotate('', xy=(4.5 + d * nx, h + d * ny), xytext=(4.0 + d * nx, 2 * h + d * ny),
               arrowprops=dict(arrowstyle='<->', color=E.VERMELHO, lw=1.0,
                               shrinkA=0, shrinkB=0))
    a.text(4.25 + 2.3 * d * nx, 1.5 * h + 2.3 * d * ny, r'$\xi$', color=E.VERMELHO,
           fontsize=E.TAM_ROTULO + 2, va='center', ha='center')
    a.set_xlim(-0.1, 4.9); a.set_ylim(-0.1, 3 * h + 0.1); a.set_aspect('equal'); a.axis('off')
    a.set_title(r'(a) Fractal até $\xi$, homogêneo acima', fontsize=E.TAM_ROTULO)
    # (b) dados
    b = axs[1]; res = dados_xi(); rs = np.array(res['r'])
    cores = E.serie(len(PARAM_XI['dq']))
    for dq, cor in zip(PARAM_XI['dq'], cores):
        rot = r'$q=q_c$' if dq == 0 else rf'$q=q_c+{E.num(dq)}$'
        m = rs >= 5                                       # abaixo de r = 5, efeitos da rede
        b.loglog(rs[m], np.array(res[str(dq)])[m], 'o-', color=cor, ms=2.4, lw=0.9, label=rot)
    ref = np.array([5, 400.0]); i5 = int(np.argmax(rs >= 5))
    y0 = res['0.0'][i5] * (ref / rs[i5]) ** (91 / 48 - 2) * 1.08
    b.loglog(ref, y0, '--', color=E.PRETO, lw=0.8)
    b.text(150, y0[0] * (150 / 5) ** (91 / 48 - 2) * 1.04, r'$\propto r^{\,d_f-2}$',
           fontsize=E.TAM_ANOTACAO, ha='left', va='bottom')
    b.set_xlabel(r'Raio $r$'); b.set_ylabel(r'Densidade $M(r)/(\pi r^2)$')
    b.set_title(r'(b) Aglomerado infinito de Moore', fontsize=E.TAM_ROTULO)
    b.grid(ls=':', which='both'); b.legend(loc='lower left', fontsize=E.TAM_ANOTACAO)
    E.log_decimal(b)
    E.salvar(fig, 'comprimento_correlacao')
    for dq in PARAM_XI['dq']:
        d = np.array(res[str(dq)])
        print(f'  dq={dq}: densidade em r={rs[3]}, {rs[12]}, {rs[-1]}: '
              f'{d[3]:.3f} {d[12]:.3f} {d[-1]:.3f}')


# ==============================================================================
# 2.21 — probabilidade de cruzamento
# ==============================================================================
def cruza(occ, S):
    """Existe aglomerado ligando a borda superior à inferior (bordas abertas)?"""
    lab, _ = label(occ, structure=S)
    return len(np.intersect1d(lab[0][lab[0] > 0], lab[-1][lab[-1] > 0])) > 0


PARAM = dict(Ls=[16, 32, 64, 128], n=2000, semente=SEMENTE,
             p_moore=[0.54, 0.64, 21], p_neumann=[0.36, 0.46, 21])


def dados_cruzamento():
    arq = os.path.join(E.AQUI, 'percolacao_cruzamento.json')
    res = E.cache_valido(arq, PARAM)
    if res is not None:
        return res
    print("  calculando a probabilidade de cruzamento (alguns minutos)...")
    res = {}
    for viz, S, (a, b, k) in (('moore', S8, PARAM['p_moore']),
                              ('neumann', S4, PARAM['p_neumann'])):
        ps = np.linspace(a, b, k)
        res[viz] = {str(L): [float(np.mean([cruza(rng.random((L, L)) >= p, S)
                                            for _ in range(PARAM['n'])])) for p in ps]
                    for L in PARAM['Ls']}
        res[viz]['p'] = ps.tolist()
    E.gravar_cache(arq, PARAM, res)
    return res


def fig_cruzamento():
    res = dados_cruzamento()
    cores = E.cores_tamanhos(PARAM['Ls'])
    marcas = E.marcas_tamanhos(PARAM['Ls'])
    fig, axs = E.figura(1, 3, altura=6.0)
    for ax, viz, tit in ((axs[0], 'neumann', r'(a) von Neumann ($z=4$)'),
                         (axs[1], 'moore', r'(b) Moore ($z=8$)')):
        for L in PARAM['Ls']:
            ax.plot(res[viz]['p'], res[viz][str(L)], marker=marcas[L], color=cores[L],
                    ms=3, label=rf'$L={L}$')
        pc = PC[viz]
        ax.axvline(pc, color=E.REFERENCIA, ls='--', lw=0.8)
        ax.text(pc - 0.0015, 0.03, rf'$p_c={E.num(pc)}$', rotation=90, va='bottom',
                ha='right', fontsize=E.TAM_ANOTACAO)
        ax.set_xlabel(r'Fração de buracos $p$')
        ax.set_ylabel(r'Probabilidade de cruzamento $R_L$')
        ax.set_title(tit)
        ax.grid(ls=':')
        E.virgula(ax)
    axs[0].legend(loc='upper right')
    # (c) colapso: Moore com o eixo reescalonado por L^(1/nu)
    c = axs[2]; nu = 4 / 3; pc = PC['moore']
    p = np.array(res['moore']['p'])
    for L in PARAM['Ls']:
        c.plot((p - pc) * L ** (1 / nu), res['moore'][str(L)], marker=marcas[L],
               color=cores[L], ms=3, label=rf'$L={L}$')
    c.axvline(0, color=E.REFERENCIA, ls='--', lw=0.8)
    c.set_xlim(-2.0, 2.0)
    c.set_xlabel(r'$(p-p_c)\,L^{1/\nu}$')
    c.set_ylabel(r'Probabilidade de cruzamento $R_L$')
    c.set_title(r'(c) Moore, eixo reescalonado')
    c.grid(ls=':'); E.virgula(c)
    E.salvar(fig, 'cruzamento_percolacao')
    # dispersão entre tamanhos, antes e depois do reescalonamento (citada no Apêndice A.7.3)
    u = np.linspace(-0.4, 0.4, 9)                     # faixa coberta por todos os tamanhos
    M = np.array([np.interp(u, (p - pc) * L ** (1 / nu), res['moore'][str(L)])
                  for L in PARAM['Ls']])
    u2 = np.linspace(-0.04, 0.04, 9)
    M2 = np.array([np.interp(u2, p - pc, res['moore'][str(L)]) for L in PARAM['Ls']])
    print(f'  dispersão entre tamanhos (Moore): bruta {M2.std(0).max():.3f}, '
          f'reescalonada {M.std(0).max():.3f}')


if __name__ == "__main__":
    fig_conectividade()
    fig_aglomerados()
    fig_ordem()
    fig_xi()
    fig_cruzamento()
