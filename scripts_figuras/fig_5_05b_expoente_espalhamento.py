"""
Seção 5.3.3: o expoente de espalhamento da colônia nos três degraus do limiar dinâmico (pedido do
orientador). Lê os dados de espalhamento_rmedio.py (não simula).

    python fig_5_05b_expoente_espalhamento.py

<r>(t) e <r^2>(t): distância média e distância quadrática média dos sítios da colônia à origem
(r_medio e R2_origem), em média sobre as realizações cuja geometria ainda é válida (mesmo critério
da Seção 5.3); a queima usa R2_queima. Expoentes efetivos: d ln <r^2>/d ln t e d ln <r>/d ln t,
entre instantes separados por um fator ~2; a tabela dá o valor em t ~ 100, L = 401.
Figura: espalhamento_3_expoente.pdf (uma coluna por degrau). Tabela impressa em LaTeX.
"""
import json, os, collections
import numpy as np
import estilo as E

E.aplicar()
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
PCS = {1.07: 0.3559, 1.45: 0.2076, 1.55: 0.1309}
L = 401
T = np.array(sorted(set(np.unique(np.geomspace(1, 2000, 60).astype(int)).tolist())), float)
rng = np.random.default_rng(2)


def ler(b):
    d = collections.defaultdict(list)
    for l in open(os.path.join(AQUI, f'espalhamento_rmedio_b{b:.4f}_moore1_n09', 'rmedio.jsonl'), encoding='utf-8'):
        if l.strip():
            r = json.loads(l)
            if r['L'] == L:
                d[r['p']].append(r['serie'])
    return d


def media(S, campo):
    M = np.array([[np.nan if x is None else x for x in s[campo]] for s in S], float)
    V = np.array([s['valido_geom'] for s in S], bool)
    n = V.sum(0)
    with np.errstate(all='ignore'):
        m = np.nanmean(np.where(V, M, np.nan), 0)
    return np.where(n >= max(3, len(S) // 4), m, np.nan)


def alfa_eff(y):
    tt, aa = [], []
    for i in range(len(T)):
        j = np.searchsorted(T, 2 * T[i])
        if j < len(T) and np.isfinite(y[i]) and np.isfinite(y[j]) and y[i] > 0:
            tt.append(np.sqrt(T[i] * T[j])); aa.append(np.log(y[j] / y[i]) / np.log(T[j] / T[i]))
    return np.array(tt), np.array(aa)


def em100(y):
    tt, aa = alfa_eff(y)
    return float(np.interp(np.log(100), np.log(tt), aa)) if len(tt) > 2 else np.nan


D = {b: ler(b) for b in PCS}
print('% ---- Tabela: expoentes efetivos em t ~ 100 (L = 401): <r^2>, <r>, queima; e o que acontece depois')
for b in PCS:
    for p in sorted(D[b]):
        S = D[b][p]
        r2, r1, q2 = media(S, 'R2_origem'), media(S, 'r_medio'), media(S, 'R2_queima')
        a2, a1, aq = em100(r2), em100(r1), em100(q2)
        bs = []
        for _ in range(200):
            S2 = [S[i] for i in rng.integers(0, len(S), len(S))]
            bs.append(em100(media(S2, 'R2_origem')))
        fim = r2[np.isfinite(r2)]
        tard = 'para' if len(fim) > 3 and fim[-1] <= fim[-4] * 1.01 else 'cresce até o corte'
        lin = (f'        ${b:.2f}$ & ${p:.2f}$ & ${p / PCS[b]:.2f}$ & ${a2:.2f}({max(1, round(np.nanstd(bs) * 100)):d})$ & '
               f'${a1:.2f}$ & ${aq:.2f}$ & {tard} \\\\')
        print(lin.replace('.', '{,}'))

cores = E.serie(6)
fig, axs = E.figura(2, 3, altura=10.5)
for j, b in enumerate(PCS):
    for c, p in zip(cores, sorted(D[b])):
        S = D[b][p]
        r1, r2 = media(S, 'r_medio'), media(S, 'R2_origem')
        axs[0, j].loglog(T, r1, color=c, lw=1.0, label=rf'$p={E.num(p, 2)}$')
        tt, aa = alfa_eff(r2)
        axs[1, j].semilogx(tt, aa, color=c, lw=1.0)
    for y, txt in ((2, 'balístico'), (2 / 1.13, r'queima, $2/d_{\min}$'), (1, 'difusivo'), (2 / 2.87, r'$2/d_w$')):
        axs[1, j].axhline(y, color=E.CINZA, ls=':', lw=0.7)
        if j == 0:
            axs[1, j].text(1.2, y + 0.03, txt, fontsize=E.TAM_ANOTACAO, color=E.CINZA_ESCURO)
    axs[0, j].set_title(rf'$b={E.num(b, 2)}$, $p^*_c={E.num(PCS[b], 3)}$')
    axs[0, j].set_xlabel(r'Tempo $t$'); axs[1, j].set_xlabel(r'Tempo $t$')
    axs[1, j].set_ylim(-0.1, 2.3)
    axs[0, j].legend(fontsize=5.5, loc='upper left')
    for ax in axs[:, j]:
        ax.grid(ls=':'); E.virgula(ax, eixos='y')
axs[0, 0].set_ylabel(r'$\langle r\rangle$')
axs[1, 0].set_ylabel(r'$d\ln\langle r^2\rangle/d\ln t$')
E.salvar(fig, 'espalhamento_3_expoente')
