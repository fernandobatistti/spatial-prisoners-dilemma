"""
Seções 5.1.6 e 5.4.2: as verificações pedidas pela avaliação externa (não simula).

    python fig_5_01_robustez.py

Lê testes_banca_moore1_eps1e-05/ (testes_banca.py), limiar_dinamico_v3_…/ e mutacao_v2_…/fina.jsonl.
Imprime: a meia altura e o cruzamento do território na grade fina; a estimativa superior em função
de psi (extrapolação da Eq. 5.1 com L = 51 e 101 na grade de passo 0,02 e L = 201 e 401 na grade fina);
o ponto médio que resulta de usar a grade fina nas duas estimativas; a meia altura com colônias de 5, 9 e
15; e a fronteira com mutação nos horizontes de 10/mu, 30/mu e 100/mu.
"""
import json, os, collections
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
TB = os.path.join(AQUI, 'testes_banca_moore1_eps1e-05')
LD = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09', 'resultados_b1.0700.json')


def jl(f):
    return [json.loads(l) for l in open(f, encoding='utf-8') if l.strip()]


def meia(ps, P):
    for i in range(len(ps) - 1):
        if P[i] >= 0.5 > P[i + 1]:
            return ps[i] + (P[i] - 0.5) / (P[i] - P[i + 1]) * (ps[i + 1] - ps[i])


def cruz(ps, a, b):
    d = np.array(a) - np.array(b)
    for i in range(len(ps) - 1):
        if d[i] * d[i + 1] <= 0 and d[i] != d[i + 1]:
            return ps[i] - d[i] * (ps[i + 1] - ps[i]) / (d[i + 1] - d[i])


D = json.load(open(LD, encoding='utf-8'))
F = collections.defaultdict(list)
for r in jl(os.path.join(TB, 'F_grade_fina.jsonl')):
    F[(r['L'], r['p'])].append(r)
pf = sorted({p for _, p in F})
Pa = {L: [np.mean([x['alc'] == 1 for x in F[(L, p)]]) for p in pf] for L in (201, 401)}
Tm = {L: [np.mean([x['frac'] for x in F[(L, p)]]) for p in pf] for L in (201, 401)}
pg = [round(0.28 + 0.02 * k, 2) for k in range(9)]
Pg = {L: [np.mean(np.array(D[f'L{L}_p{p:.4f}']['alc']) == 1) for p in pg] for L in (51, 101, 201, 401)}
Tg = {L: [np.mean(D[f'L{L}_p{p:.4f}']['frac']) for p in pg] for L in (201, 401)}
print('grade fina: meia altura L=201 %.4f (grossa %.4f); L=401 %.4f (grossa %.4f); cruzamento %.4f (grossa %.4f)' % (
    meia(pf, Pa[201]), meia(pg, Pg[201]), meia(pf, Pa[401]), meia(pg, Pg[401]), cruz(pf, Tm[201], Tm[401]), cruz(pg, Tg[201], Tg[401])))
Ls = np.array([51, 101, 201, 401.])
y = np.array([meia(pg, Pg[51]), meia(pg, Pg[101]), meia(pf, Pa[201]), meia(pf, Pa[401])])
res = []
for psi in np.round(np.arange(50, 251) / 100, 2):   # arredondado: inclui psi = 1,40 na faixa de 0,9 a 1,4
    x = Ls ** -psi; a = np.cov(x, y, bias=True)[0, 1] / np.var(x); pc = y.mean() - a * x.mean()
    res.append((psi, pc, np.sum((y - pc - a * x) ** 2)))
res = np.array(res); k = res[:, 2].argmin()
ok = res[(res[:, 0] >= 0.9) & (res[:, 0] <= 1.4)]
print('extrapolação: melhor psi %.2f -> %.4f; com 0,9 <= psi <= 1,4: %.4f a %.4f' % (res[k, 0], res[k, 1], ok[:, 1].min(), ok[:, 1].max()))
cz = cruz(pf, Tm[201], Tm[401])
print('ponto médio com a grade fina nas duas estimativas: (%.4f + %.4f)/2 = %.4f' % (cz, res[k, 1], 0.5 * (cz + res[k, 1])))
N = collections.defaultdict(list)
for r in jl(os.path.join(TB, 'N_colonia.jsonl')):
    N[(r['n0'], r['p'])].append(r)
pn = sorted({p for _, p in N})
m = {n0: meia(pn, [np.mean([x['alc'] == 1 for x in N[(n0, p)]]) for p in pn]) for n0 in (5, 15)}
m[9] = meia(pn, [np.mean(np.array(D[f'L201_p{p:.4f}']['alc']) == 1) for p in pn])
print('colônia inicial, meia altura em L=201: 5x5 %.4f; 9x9 %.4f; 15x15 %.4f' % (m[5], m[9], m[15]))
H = collections.defaultdict(list)
for r in jl(os.path.join(TB, 'H_horizonte.jsonl')):
    H[(r['K'], r['L'], r['p'])].append(r)
ph = sorted({p for _, _, p in H})
fina = [r for r in jl(os.path.join(AQUI, 'mutacao_v2_moore1_eps1e-05_n09', 'fina.jsonl')) if r['b'] == 1.07 and r['mu'] == 3e-3]
for L in (101, 201):
    lin = []
    for K in (10, 30, 100):
        if K == 30:
            P = [np.mean([x['t_alc'] > 0 for x in fina if x['L'] == L and round(x['p'], 2) == p] or [np.nan]) for p in ph]
        else:
            P = [np.mean([x['t_alc'] > 0 for x in H[(K, L, p)]]) for p in ph]
        P = [v for v in P if np.isfinite(v)]
        lin.append('%d/mu: %.4f' % (K, meia(ph[:len(P)], P)))
    print(f'fronteira com mutação, L={L}: ' + '; '.join(lin))
