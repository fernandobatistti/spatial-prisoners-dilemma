"""
Seção 5.3.3: o expoente de espalhamento da colônia; Seção 5.3.4: o teste perto do limiar.
Lê os dados de espalhamento_rmedio.py (não simula).

Modo original da dissertação (figura e tabela da Seção 5.3.3, L = 401):
    python fig_5_05b_expoente_espalhamento.py

Modo crítico, diagnóstico de cada tamanho (tabela .txt e figura de quatro painéis, só em
resultados_verificacao, não vai para a dissertação):
    python fig_5_05b_expoente_espalhamento.py --critico --L 1001
    python fig_5_05b_expoente_espalhamento.py --critico --L 2001 --b 1.07

Modo crítico para a dissertação (Seção 5.3.4: figura espalhamento_4_critico.pdf, em ../figuras,
e tabela LaTeX em resultados_verificacao/tab_5_12_critico.txt, com L = 1001 e 2001 juntos):
    python fig_5_05b_expoente_espalhamento.py --critico-dissertacao

<r^2>(t): distância quadrática média dos sítios da colônia à origem (o centro da colônia inicial),
r^2 = X^2 + Y^2 com X e Y desembrulhadas, em média sobre as realizações cuja geometria ainda é
válida, PONDERADA PELA MASSA: <r^2> = soma_a N_a R2_a / soma_a N_a. As curvas são cortadas no
primeiro instante em que a fração de realizações válidas cai abaixo de 90%. Expoente efetivo:
d ln <r^2>/d ln t entre instantes separados por um fator ~2, situado na média geométrica dos dois.
A referência balística é a da rede limpa com a colônia inicial de lado 9, Eq. (4.2), avaliada da
mesma forma.

23/12/2026: em p = 0, as 60 realizações são iguais e o desvio das reamostragens é nulo: a tabela deixa de
imprimir o parêntese (1) nessas três linhas. Nenhum número e nenhuma figura mudam.
19/12/2026: p*_c (coluna p/p*_c da tabela e títulos dos painéis) passa a ser o de sete tamanhos da Tabela
5.1, lido de resultados_verificacao/tabelas_limiar.json (gravado por tabelas_limiar.py); sem o arquivo,
usa o de quatro tamanhos, como antes. Nada mais muda.
03/12/2026: os painéis de cima da Figura 5.8 passam de <r> para <r^2>, a grandeza cujo expoente os
painéis de baixo mostram, e a coluna do expoente de <r> sai da tabela (era a metade do de <r^2>).
O modo crítico foi reorganizado sem mudar nenhum número: os cálculos e a ordem dos sorteios do
bootstrap são os mesmos, e as tabelas tab_critico_*.txt saem idênticas às anteriores.
"""
import argparse
import collections
import io
import json
import os
import numpy as np
import estilo as E

E.aplicar()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

AQUI = os.path.dirname(os.path.abspath(__file__))
PCS_QUATRO = {1.07: 0.3559, 1.45: 0.2076, 1.55: 0.1309}      # Tabela 5.1 até 18/12/2026: quatro tamanhos


def _pcs():
    """p*_c de cada b: o de sete tamanhos da Tabela 5.1, se tabelas_limiar.py já gravou o JSON."""
    arq = os.path.join(AQUI, 'resultados_verificacao', 'tabelas_limiar.json')
    if not os.path.exists(arq):
        print('[aviso] falta resultados_verificacao/tabelas_limiar.json (rode tabelas_limiar.py); '
              'p*_c de quatro tamanhos')
        return dict(PCS_QUATRO)
    J = json.load(open(arq, encoding='utf-8'))['b']
    return {b: J[f'{b:g}']['ponto'] for b in PCS_QUATRO}


PCS = _pcs()
N0 = 9
FRACAO_VALIDA = 0.9
DMIN = 1.1307
DW = 2.87


def _cores(n):
    """de azul a vermelho, como E.serie; com oito curvas, acrescenta as pontas escuras em vez
    de usar o meio pálido de um mapa contínuo (as curvas perto do limiar ficavam quase brancas)"""
    if n == 1:
        return [E.AZUL]
    if 2 <= n <= 7:
        return E.serie(n)
    if n == 8:
        return [E.AZUL_ESCURO, E.AZUL, E.AZUL_MEDIO, '#8080c0', '#c08080', E.VERMELHO_MEDIO,
                E.VERMELHO, E.VERMELHO_ESCURO]
    return list(plt.get_cmap('RdBu_r')(np.r_[np.linspace(0.0, 0.32, n // 2),
                                             np.linspace(0.68, 1.0, n - n // 2)]))


def matriz(S, campo):
    return np.array([[np.nan if x is None else x for x in s[campo]] for s in S], float)


def media_massa(S, campo):
    """Média ponderada pela massa sobre todas as realizações válidas (corte de 90%)."""
    M, N = matriz(S, campo), matriz(S, 'N_col')
    V = matriz(S, 'valido_geom') == 1
    w = np.where(V & np.isfinite(M), N, 0.0)
    with np.errstate(all='ignore'):
        y = np.nansum(np.where(w > 0, M * N, 0.0), 0) / w.sum(0)
    ok = V.mean(0) >= FRACAO_VALIDA
    j = len(ok) if ok.all() else int(np.argmin(ok))
    y[j:] = np.nan
    return y


def media_massa_ativas(S, campo, min_ativas=None):
    """Média ponderada pela massa apenas sobre realizações sem ciclo detectado ('ativas') e
    dentro da janela geométrica, cortada quando menos de 90% das ativas continuam dentro da
    janela ou restam menos de min_ativas ativas válidas. Atenção: 'ativa' quer dizer só que o
    estado ainda não se repetiu; uma frente ancorada com atividade interna de período longo
    continua 'ativa'. Em b = 1,07 isso não acontece (o diagnostico_critico.py não acha nenhuma
    realização 'ativa' com a frente parada); nos degraus mais altos, com ciclos longos, acontece."""
    if min_ativas is None:
        min_ativas = min(10, max(3, len(S) // 6))
    M, N = matriz(S, campo), matriz(S, 'N_col')
    V = matriz(S, 'valido_geom') == 1
    A = matriz(S, 'ativa') == 1
    AV = A & V
    w = np.where(AV & np.isfinite(M), N, 0.0)
    with np.errstate(all='ignore'):
        y = np.nansum(np.where(w > 0, M * N, 0.0), 0) / w.sum(0)
    n_ativas = A.sum(0)
    n_av = AV.sum(0)
    frac_av = np.divide(n_av, n_ativas, out=np.zeros_like(n_av, dtype=float), where=n_ativas > 0)
    ok = (frac_av >= FRACAO_VALIDA) & (n_av >= min_ativas)
    if not ok.any():
        y[:] = np.nan
        return y
    j = len(ok) if ok.all() else int(np.argmin(ok))
    y[j:] = np.nan
    return y


def sobrevivencia_ativa(S):
    """Fração das realizações sem ciclo detectado, cortada quando mais de 10% das ativas já
    saíram da janela geométrica. Em b = 1,07, equivale à fração de frentes que ainda avançam
    (diagnostico_critico.py); nos degraus mais altos, com ciclos longos, superestima essa
    fração, porque conta como viva uma frente ancorada cujo estado ainda não se repetiu."""
    A = matriz(S, 'ativa') == 1
    V = matriz(S, 'valido_geom') == 1
    n_ativas = A.sum(0)
    n_av = (A & V).sum(0)
    frac_av = np.divide(n_av, n_ativas, out=np.ones_like(n_av, dtype=float), where=n_ativas > 0)
    p_at = A.mean(0)
    ok = frac_av >= FRACAO_VALIDA
    j = len(ok) if ok.all() else int(np.argmin(ok))
    p_at[j:] = np.nan
    return p_at


def media_queima(S, T, L):
    t_queima = L // 2 - 1 - (N0 - 1) // 2
    M, N = matriz(S, 'R2_queima'), matriz(S, 'N_queima')
    with np.errstate(all='ignore'):
        y = np.nansum(M * N, 0) / np.nansum(N, 0)
    y[T > t_queima] = np.nan
    return y


def alfa_eff(y, T):
    tt, aa = [], []
    for i in range(len(T)):
        j = np.searchsorted(T, 2 * T[i])
        if j < len(T) and np.isfinite(y[i]) and np.isfinite(y[j]) and y[i] > 0:
            tt.append(np.sqrt(T[i] * T[j]))
            aa.append(np.log(y[j] / y[i]) / np.log(T[j] / T[i]))
    return np.array(tt), np.array(aa)


def em_t(y, T, t_ref):
    tt, aa = alfa_eff(y, T)
    if len(tt) > 2 and tt[0] <= t_ref <= tt[-1]:
        return float(np.interp(np.log(t_ref), np.log(tt), aa))
    return np.nan


def _ep(bs_arr):
    valid = [x for x in bs_arr if np.isfinite(x)]
    return float(np.std(valid)) if len(valid) > 10 else np.nan


_FUNDO = dict(bbox=dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.85), zorder=10)


def _referencias(ax, rotulos=True, x_texto=1.2, x_dir=None):
    """As três linhas de referência; com x_dir, os rótulos das duas de baixo vão para a direita, fora das curvas."""
    for y, txt in ((2 / DMIN, r'queima, $2/d_{\min}$'), (1, 'difusivo'), (2 / DW, r'$2/d_w$')):
        ax.axhline(y, color=E.CINZA, ls=':', lw=0.7)
        if rotulos:
            dir_ = x_dir is not None and y <= 1
            ax.text(x_dir if dir_ else x_texto, y + 0.03, txt, fontsize=E.TAM_ANOTACAO, color=E.CINZA_ESCURO,
                    ha='right' if dir_ else 'left', **_FUNDO)


# ==============================================================================
# MODO ORIGINAL DA DISSERTAÇÃO (figura e tabela da Seção 5.3.3)
# ==============================================================================
def rodar_dissertacao():
    L = 401
    T = np.array(sorted(set(np.unique(np.geomspace(1, 2000, 60).astype(int)).tolist())), float)
    rng = np.random.default_rng(2)

    def ler(b):
        d = collections.defaultdict(list)
        arq = os.path.join(AQUI, f'espalhamento_rmedio_b{b:.4f}_moore1_n09', 'rmedio.jsonl')
        for l in open(arq, encoding='utf-8'):
            if l.strip():
                r = json.loads(l)
                if r['L'] == L:
                    d[r['p']].append(r['serie'])
        return d

    R2_LIMPA = ((N0 + 2 * T) ** 2 - 1) / 6.0
    D = {b: ler(b) for b in PCS}
    buf = io.StringIO()

    def out(s):
        print(s)
        buf.write(s + '\n')

    out('% ---- Tabela: expoentes efetivos em t ~ 100 (L = 401), média ponderada pela massa, corte de 90%')
    out(f'% referência balística da rede limpa (colônia {N0}x{N0}) em t ~ 100: {em_t(R2_LIMPA, T, 100):.3f}')
    out('% colunas: b, p, p/p*_c, alfa de <r^2> da colônia (EP de 200 reamostragens), alfa de <r^2> da '
        'queima, realizações que saem da janela até T_MAX')
    for b in PCS:
        for p in sorted(D[b]):
            S = D[b][p]
            r2, q2 = media_massa(S, 'R2_origem'), media_queima(S, T, L)
            a2, aq = em_t(r2, T, 100), em_t(q2, T, 100)
            bs = [em_t(media_massa([S[i] for i in rng.integers(0, len(S), len(S))], 'R2_origem'), T, 100)
                  for _ in range(200)]
            V = matriz(S, 'valido_geom') == 1
            saem = int((~V[:, -1]).sum())
            ep = float(np.nanstd(bs))
            par = '' if ep < 1e-9 else f'({max(1, round(ep * 100)):d})'      # p = 0: realizações iguais, desvio nulo
            lin = (f'        ${b:.2f}$ & ${p:.2f}$ & ${p / PCS[b]:.2f}$ & ${a2:.2f}{par}$ & '
                   f'${aq:.2f}$ & ${saem}$ \\\\')
            out(lin.replace('.', '{,}'))
    os.makedirs(os.path.join(AQUI, 'resultados_verificacao'), exist_ok=True)
    open(os.path.join(AQUI, 'resultados_verificacao', 'tab_5_11_expoentes.txt'), 'w', encoding='utf-8').write(buf.getvalue())

    cores = E.serie(6)
    fig, axs = E.figura(2, 3, altura=10.5)
    tb, ab = alfa_eff(R2_LIMPA, T)
    for j, b in enumerate(PCS):
        for c, p in zip(cores, sorted(D[b])):
            S = D[b][p]
            r2 = media_massa(S, 'R2_origem')
            axs[0, j].loglog(T, r2, color=c, lw=1.0, label=rf'$p={E.num(p, 2)}$')
            tt, aa = alfa_eff(r2, T)
            axs[1, j].semilogx(tt, aa, color=c, lw=1.0)
        axs[0, j].loglog(T, R2_LIMPA, color=E.PRETO, ls='--', lw=0.8, zorder=0)
        axs[1, j].semilogx(tb, ab, color=E.PRETO, ls='--', lw=0.8, zorder=0)
        _referencias(axs[1, j], rotulos=(j == 0), x_texto=0.64, x_dir=1500)
        if j == 0:
            axs[1, j].text(0.64, 2.05, 'balístico, rede limpa', fontsize=E.TAM_ANOTACAO, color=E.CINZA_ESCURO,
                           **_FUNDO)
        axs[0, j].set_title(rf'({"abc"[j]}) $b={E.num(b, 2)}$, $p^*_c={E.num(PCS[b], 3)}$')
        axs[1, j].set_title(rf'({"def"[j]}) $b={E.num(b, 2)}$')
        axs[1, j].set_xlim(0.58, 2.2e3)               # espaço para os rótulos à esquerda das curvas
        axs[0, j].set_xlabel(r'Tempo $t$')
        axs[1, j].set_xlabel(r'Tempo $t$')
        axs[0, j].set_ylim(5, 2e5)
        axs[1, j].set_ylim(-0.1, 2.3)
        axs[0, j].legend(fontsize=5.5, loc='upper left')
        for ax in axs[:, j]:
            ax.grid(ls=':')
        E.virgula(axs[1, j], eixos='y')
    axs[0, 0].set_ylabel(r'$\langle r^2\rangle$')
    axs[1, 0].set_ylabel(r'$d\ln\langle r^2\rangle/d\ln t$')
    E.salvar(fig, 'espalhamento_3_expoente')


# ==============================================================================
# MODO CRÍTICO (L = 1001 e 2001, perto de p*_c)
# ==============================================================================
def pasta_critica(b, L):
    return os.path.join(AQUI, f'espalhamento_rmedio_critico_b{b:.4f}_L{L}_moore1_n0{N0}')


def calcular_critico(b, L):
    """Tudo o que as tabelas do modo crítico usam, na mesma ordem de sorteios da versão anterior."""
    pasta = pasta_critica(b, L)
    arq = os.path.join(pasta, 'rmedio.jsonl')
    meta_arq = os.path.join(pasta, 'meta.json')
    if not os.path.exists(arq) or not os.path.exists(meta_arq):
        return None
    meta = json.load(open(meta_arq, encoding='utf-8'))
    T = np.array(meta['instantes'], float)
    R2_LIMPA = ((N0 + 2 * T) ** 2 - 1) / 6.0
    rng = np.random.default_rng(2)

    D = collections.defaultdict(list)
    for l in open(arq, encoding='utf-8'):
        if l.strip():
            r = json.loads(l)
            if int(r['L']) == L:
                D[round(float(r['p']), 6)].append(r['serie'])

    ps = sorted(D)
    t_refs = [100, 300, 450, 1000] if L >= 1500 else [100, 300, 450]
    linhas = []
    for p in ps:
        S = D[p]
        r2_tod = media_massa(S, 'R2_origem')
        r2_ati = media_massa_ativas(S, 'R2_origem')
        tt_a, _ = alfa_eff(r2_ati, T)
        t_max_at = tt_a[-1] if len(tt_a) else np.nan
        V = matriz(S, 'valido_geom') == 1
        saem = int((~V[:, -1]).sum())
        vals = []
        for tr in t_refs:
            vt = em_t(r2_tod, T, tr)
            va = em_t(r2_ati, T, tr)
            bs_t = [em_t(media_massa([S[i] for i in rng.integers(0, len(S), len(S))], 'R2_origem'), T, tr)
                    for _ in range(200)] if np.isfinite(vt) else []
            bs_a = [em_t(media_massa_ativas([S[i] for i in rng.integers(0, len(S), len(S))], 'R2_origem'), T, tr)
                    for _ in range(200)] if np.isfinite(va) else []
            vals.append((vt, _ep(bs_t), va, _ep(bs_a)))
        linhas.append(dict(p=p, n=len(S), saem=saem, t_max_at=t_max_at, vals=vals))
    return dict(b=b, L=L, T=T, R2_LIMPA=R2_LIMPA, D=D, ps=ps, t_refs=t_refs, linhas=linhas, meta=meta)


def rodar_critico(b, L):
    res = calcular_critico(b, L)
    if res is None:
        raise SystemExit(f'[ERRO] Dados não encontrados em {pasta_critica(b, L)}. '
                         f'Rode espalhamento_rmedio.py --critico --L {L} primeiro.')
    T, R2_LIMPA, D, ps, t_refs, meta = (res[k] for k in ('T', 'R2_LIMPA', 'D', 'ps', 't_refs', 'meta'))
    buf = io.StringIO()

    def out(s):
        print(s)
        buf.write(s + '\n')

    out(f'% ---- Teste crítico em b = {b:.4f}, L = {L} (T_MAX = {meta["t_max"]})')
    out(f'% referência balística (rede limpa, {N0}x{N0}): ' +
        ', '.join(f't~{tr}: {em_t(R2_LIMPA, T, tr):.3f}' for tr in t_refs if np.isfinite(em_t(R2_LIMPA, T, tr))))
    cab = f'{"p":>7} {"N_sem":>5} {"saem":>5} {"t_max_at":>8} ' + \
          ' '.join(f'{"tod@" + str(tr):>11} {"ati@" + str(tr):>11}' for tr in t_refs)
    out(cab)
    out('-' * len(cab))

    def fmt_val(v, ep):
        if not np.isfinite(v):
            return f'{"---":>11}'
        if np.isfinite(ep):
            return f'{v:5.2f}({max(1, round(ep * 100)):02d})'.rjust(11)
        return f'{v:11.2f}'

    for lin in res['linhas']:
        partes = [f'{fmt_val(vt, et)} {fmt_val(va, ea)}' for vt, et, va, ea in lin['vals']]
        tmax_str = f'{lin["t_max_at"]:8.0f}' if np.isfinite(lin['t_max_at']) else f'{"---":>8}'
        out(f'{lin["p"]:7.3f} {lin["n"]:5d} {lin["saem"]:5d} {tmax_str} ' + ' '.join(partes))

    pasta_out = os.path.join(AQUI, 'resultados_verificacao')
    os.makedirs(pasta_out, exist_ok=True)
    arq_tab = os.path.join(pasta_out, f'tab_critico_b{b:.4f}_L{L}.txt')
    open(arq_tab, 'w', encoding='utf-8').write(buf.getvalue())
    print(f'Tabela salva em: {arq_tab}')

    cores = _cores(len(ps))
    fig, axs = E.figura(2, 2, altura=11.0)
    tb, ab = alfa_eff(R2_LIMPA, T)

    for c, p in zip(cores, ps):
        S = D[p]
        r2_tod = media_massa(S, 'R2_origem')
        r2_ati = media_massa_ativas(S, 'R2_origem')
        p_at = sobrevivencia_ativa(S)
        tt_t, aa_t = alfa_eff(r2_tod, T)
        tt_a, aa_a = alfa_eff(r2_ati, T)
        lbl = rf'$p={E.num(p, 3)}$'
        axs[0, 0].loglog(T, r2_ati, color=c, lw=1.1, label=lbl)
        axs[0, 1].loglog(T, p_at, color=c, lw=1.1)
        axs[1, 0].semilogx(tt_t, aa_t, color=c, lw=1.1)
        axs[1, 1].semilogx(tt_a, aa_a, color=c, lw=1.1)

    axs[0, 0].loglog(T, R2_LIMPA, color=E.PRETO, ls='--', lw=0.8, label='rede limpa')
    t_g = T[(T >= 30) & (T <= T[-1])]
    axs[0, 0].loglog(t_g, 0.35 * (t_g ** (2 / DMIN)), color=E.CINZA_ESCURO, ls=':', lw=0.8,
                     label=r'inclinação $2/d_{\min}$')
    axs[0, 0].set_title(r'(a) $\langle r^2 \rangle(t)$, sem ciclo detectado')
    axs[0, 0].set_xlabel(r'Tempo $t$')
    axs[0, 0].set_ylabel(r'$\langle r^2 \rangle$')
    axs[0, 0].grid(ls=':')
    axs[0, 0].legend(fontsize=5.5, loc='upper left')

    t_s = T[(T >= 20) & (T <= T[-1])]
    axs[0, 1].loglog(t_s, 0.9 * (t_s / 20.0) ** (-0.092), color=E.PRETO, ls='--', lw=0.8,
                     label=r'inclinação $-0{,}092$ (amplitude arbitrária)')
    axs[0, 1].set_title(r'(b) Fração sem ciclo detectado')
    axs[0, 1].set_xlabel(r'Tempo $t$')
    axs[0, 1].set_ylabel(r'$P_{\mathrm{ativa}}(t)$')
    axs[0, 1].set_ylim(0.05, 1.15)
    axs[0, 1].grid(ls=':')
    axs[0, 1].legend(fontsize=5.5, loc='lower left')

    for ax, titulo in ((axs[1, 0], r'(c) $\alpha_{\mathrm{eff}}$, todas as válidas'),
                       (axs[1, 1], r'(d) $\alpha_{\mathrm{eff}}$, sem ciclo detectado')):
        ax.semilogx(tb, ab, color=E.PRETO, ls='--', lw=0.8, zorder=0)
        _referencias(ax, rotulos=True, x_texto=1.5)
        ax.set_title(titulo)
        ax.set_xlabel(r'Tempo $t$')
        ax.set_ylabel(r'$d\ln\langle r^2\rangle/d\ln t$')
        ax.set_ylim(-0.1, 2.3)
        ax.grid(ls=':')
        E.virgula(ax, eixos='y')

    arq_fig = os.path.join(pasta_out, f'espalhamento_critico_b{b:.4f}_L{L}.pdf')
    fig.savefig(arq_fig, format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Figura salva em: {arq_fig}')


def rodar_critico_dissertacao(b, tamanhos=(1001, 2001)):
    """A figura (espalhamento_4_critico.pdf) e a tabela (tab_5_12_critico.txt) da Seção 5.3.4."""
    res = {L: calcular_critico(b, L) for L in tamanhos}
    res = {L: r for L, r in res.items() if r is not None}
    if not res:
        raise SystemExit('[ERRO] Nenhum dado do modo crítico encontrado. Rode antes '
                         'espalhamento_rmedio.py --critico --L 1001 (e --L 2001).')
    todos_p = sorted({p for r in res.values() for p in r['ps']})
    cor = dict(zip(todos_p, _cores(len(todos_p))))
    T_REFS = [100, 300, 450, 1000]

    # ---------------------------------------------------------------- tabela LaTeX
    buf = io.StringIO()

    def out(s):
        print(s)
        buf.write(s + '\n')

    def fmt(v, ep):
        if not np.isfinite(v):
            return '---'
        s = f'{v:.2f}'.replace('.', '{,}')
        return f'${s}({max(1, round(ep * 100)):d})$' if np.isfinite(ep) else f'${s}$'

    out(f'% ---- Tabela da Seção 5.3.4: expoente efetivo de <r^2> perto do limiar, b = {b:.2f}, '
        f'média ponderada pela massa sobre todas as realizações válidas, corte de 90%')
    out('% colunas: L, p, realizações que saem da janela até T_MAX, alfa_eff em t ~ 100, 300, 450 e 1000 '
        '(EP: desvio padrão de 200 reamostragens das sementes)')
    Tmaior = max(res.values(), key=lambda r: r['T'][-1])
    ref = [em_t(Tmaior['R2_LIMPA'], Tmaior['T'], tr) for tr in T_REFS]
    out('        \\multicolumn{3}{@{}l}{rede limpa, Eq.~\\eqref{eq:balistico}} & ' +
        ' & '.join(fmt(v, np.nan) for v in ref) + ' \\\\')
    for L, r in sorted(res.items()):
        out('        \\midrule')
        for lin in r['linhas']:
            cel = []
            for tr in T_REFS:
                if tr in r['t_refs']:
                    vt, et, _, _ = lin['vals'][r['t_refs'].index(tr)]
                    cel.append(fmt(vt, et))
                else:
                    cel.append('---')
            out(f'        ${L}$ & ${E.num(lin["p"], 3)}$ & ${lin["saem"]}$ & ' + ' & '.join(cel) + ' \\\\')
    pasta_out = os.path.join(AQUI, 'resultados_verificacao')
    os.makedirs(pasta_out, exist_ok=True)
    open(os.path.join(pasta_out, 'tab_5_12_critico.txt'), 'w', encoding='utf-8').write(buf.getvalue())

    # ---------------------------------------------------------------- figura
    fig, axs = E.figura(1, len(res), altura=6.6, squeeze=False)
    axs = axs[0]
    for k, (L, r) in enumerate(sorted(res.items())):
        ax = axs[k]
        T = r['T']
        tb, ab = alfa_eff(r['R2_LIMPA'], T)
        ax.semilogx(tb, ab, color=E.PRETO, ls='--', lw=0.8, zorder=0)
        for p in r['ps']:
            tt, aa = alfa_eff(media_massa(r['D'][p], 'R2_origem'), T)
            ax.semilogx(tt, aa, color=cor[p], lw=1.0)
        _referencias(ax, rotulos=(k == 0), x_texto=1.3)
        if k == 0:
            ax.text(1.3, 2.05, 'balístico, rede limpa', fontsize=E.TAM_ANOTACAO, color=E.CINZA_ESCURO, **_FUNDO)
        ax.set_title(rf'({chr(97 + k)}) $L={L}$, $T_{{\max}}={r["meta"]["t_max"]}$')
        ax.set_xlabel(r'Tempo $t$')
        ax.set_ylim(-0.1, 2.3)
        ax.set_xlim(1, 2.2e3)
        ax.grid(ls=':')
        E.virgula(ax, eixos='y')
    axs[0].set_ylabel(r'$d\ln\langle r^2\rangle/d\ln t$')
    alcas = [Line2D([], [], color=cor[p], lw=1.2) for p in todos_p]
    rotulos = [rf'$p={E.num(p, 3)}$' for p in todos_p]
    ncol = min(4, len(todos_p))
    try:                                            # matplotlib 3.7 ou mais novo
        fig.legend(alcas, rotulos, loc='outside lower center', ncol=ncol, frameon=False,
                   fontsize=E.TAM_ANOTACAO)
    except ValueError:                              # versões antigas: logo abaixo dos eixos
        fig.legend(alcas, rotulos, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=ncol,
                   frameon=False, fontsize=E.TAM_ANOTACAO)
    E.salvar(fig, 'espalhamento_4_critico')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--critico', action='store_true')
    ap.add_argument('--critico-dissertacao', action='store_true')
    ap.add_argument('--b', type=float, default=1.07)
    ap.add_argument('--L', type=int, default=1001)
    ap.add_argument('--sem-tex', action='store_true')
    args = ap.parse_args()
    if args.sem_tex:
        plt.rcParams['text.usetex'] = False
    if args.critico_dissertacao:
        rodar_critico_dissertacao(args.b)
    elif args.critico:
        rodar_critico(args.b, args.L)
    else:
        rodar_dissertacao()
