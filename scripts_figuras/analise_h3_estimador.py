"""
Seção 5.5.6: o teste decisivo com incertezas e com o estimador exato da previsão (não simula).

    python analise_h3_estimador.py      # ~2 min

(1) mu * mediana(t_alc), com a incerteza por reamostragem das realizações (16% a 84%), nas oito
    células e seis taxas; (2) a mediana, semente a semente, da razão previsto/medido com dois
    estimadores da previsão: n_alc / (mu <N_f>) (Eq. 5.6) e o exato, soma de 1/(mu N_f,i) sobre as
    mutações da própria realização até o alcance.
"""
import json, os, collections
import numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__))
F55 = os.path.join(AQUI, 'final_55_moore1_eps1e-05_n09'); MV2 = os.path.join(AQUI, 'mutacao_v2_moore1_eps1e-05_n09')
CEL = [(1.07, 0.40), (1.07, 0.42), (1.07, 0.44), (1.45, 0.36), (1.45, 0.38), (1.45, 0.40), (1.55, 0.16), (1.55, 0.18)]
MUS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
rng = np.random.default_rng(7)
A = collections.defaultdict(dict)
for l in open(os.path.join(F55, 'A_evento_raro.jsonl'), encoding='utf-8'):
    r = json.loads(l)
    if r['L'] == 101 and (r['b'], round(r['p'], 2)) in CEL:
        A[(r['b'], round(r['p'], 2))][r['s']] = r
T = collections.defaultdict(dict)
for f in (os.path.join(F55, 'B_decisivo.jsonl'), os.path.join(MV2, 'fina.jsonl')):
    for l in open(f, encoding='utf-8'):
        r = json.loads(l)
        if r.get('L', 101) == 101 and (r['b'], round(r['p'], 2)) in CEL:
            T[(r['b'], round(r['p'], 2), r['mu'])][r['s']] = r['t_alc']


def v(x, c=2):
    return f'{x:.{c}f}'.replace('.', '{,}')


print('% ---- Tabela 5.20 com incertezas: mu * mediana(t_alc) e a previsão mediana(n_alc)/<N_f>')
resumo = []
for b, p in CEL:
    rods = A[(b, p)]
    nf = np.mean([e[4] for r in rods.values() for e in r['eventos']])
    nal = np.array([r['n_alc'] for r in rods.values() if r['inicial'] == 'ancorou' and r['n_alc'] > 0])
    lin = []
    for mu in MUS:
        t = np.array([x for x in T[(b, p, mu)].values() if x > 0])
        if len(t) < 11:
            lin.append('---'); continue
        med = mu * np.median(t)
        bs = [mu * np.median(rng.choice(t, len(t))) for _ in range(300)]
        e = (np.percentile(bs, 84) - np.percentile(bs, 16)) / 2
        lin.append(f'${v(med)}({max(1, round(e * 100))})$')
    print(f'        ${v(b)}$ & ${v(p)}$ & ' + ' & '.join(lin) + f' & ${v(np.median(nal) / nf)}$ \\\\')
    # razões com os dois estimadores
    for mu in MUS[:4]:
        q1, q2 = [], []
        for s, r in rods.items():
            if r['inicial'] != 'ancorou' or r['n_alc'] <= 0:
                continue
            tb = T[(b, p, mu)].get(s, -1)
            if tb <= 0:
                continue
            ev = r['eventos'][:r['n_alc']]
            q1.append((r['n_alc'] / (mu * nf)) / tb)
            q2.append(sum(1.0 / (mu * e[4]) for e in ev) / tb)
        resumo.append((b, p, mu, np.median(q1), np.median(q2)))
print('% ---- razão previsto/medido: Eq. 5.6 e estimador exato')
for b, p, mu, a, e in resumo:
    print(f'   b={b} p={p} mu={mu:.0e}: Eq. 5.6 {a:.2f}   exato {e:.2f}   (exato/Eq. 5.6 = {e / a:.2f})')
