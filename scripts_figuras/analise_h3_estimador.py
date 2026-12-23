"""
Seções 5.5.4 e 5.5.6: o teste decisivo com incertezas, as colônias que não precisam de mutação, os dois
estimadores da previsão e o que há por trás do sorteio independente (não simula).

    python analise_h3_estimador.py      # segundos

H3 trata da colônia aprisionada. Por isso, as partes 1, 2 e 4 usam só as sementes em que a frente ancora sem
mutação (campo "inicial" da parte A de final_55.py), as mesmas da previsão. As outras, que alcançam a borda
sem precisar de mutação, ficam na parte 3.
(1) mu * mediana(t_alc), com a incerteza por reamostragem das realizações (metade da faixa de 16% a 84%), nas
    oito células e seis taxas, e a previsão mediana(n_alc) / <N_f>;
(2) a razão entre esse produto em mu = 1e-4 e em 3e-4 e 1e-3, com a faixa de 95% da reamostragem pareada das
    sementes: ela é 1 se a escala do tempo é 1/mu, e 0,33 e 0,10 se o tempo não depende da taxa; e a mesma razão
    contando como tempo infinito o das colônias que não alcançam a borda no horizonte;
(3) quantas das 400 colônias de cada célula alcançam a borda sem mutação, em quantos passos, e o produto da
    parte 1 se elas fossem juntadas às outras;
(4) a mediana, semente a semente, da razão previsto/medido com dois estimadores da previsão, n_alc / (mu <N_f>)
    (Eq. previsao-raro) e o exato, a soma de 1/(mu N_f,i) sobre as mutações da própria realização até o alcance;
(5) nas onze células do evento raro: a correlação entre os avanços de mutações seguidas, dentro da realização, e,
    nas oito do teste, a correlação de postos entre n_alc e t_alc, duas histórias de mutação na mesma rede.
Grava resultados_verificacao/analise_h3_estimador.txt.
"""
import json, os, collections
import numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__))
F55 = os.path.join(AQUI, 'final_55_moore1_eps1e-05_n09'); MV2 = os.path.join(AQUI, 'mutacao_v2_moore1_eps1e-05_n09')
CEL = [(1.07, 0.40), (1.07, 0.42), (1.07, 0.44), (1.45, 0.36), (1.45, 0.38), (1.45, 0.40), (1.55, 0.16), (1.55, 0.18)]
CEL_A = [(1.07, 0.40), (1.07, 0.42), (1.07, 0.44), (1.07, 0.46), (1.45, 0.36), (1.45, 0.38), (1.45, 0.40), (1.45, 0.42),
         (1.55, 0.16), (1.55, 0.18), (1.55, 0.20)]
MUS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
SAIDA = []


def out(s=''):
    """Imprime e guarda, para gravar em resultados_verificacao/."""
    print(s)
    SAIDA.append(s)


def v(x, c=2):
    return f'{x:.{c}f}'.replace('.', '{,}')


def posto(x):
    return np.argsort(np.argsort(x)).astype(float)


A = collections.defaultdict(dict)
for l in open(os.path.join(F55, 'A_evento_raro.jsonl'), encoding='utf-8'):
    r = json.loads(l)
    if r['L'] == 101 and (r['b'], round(r['p'], 2)) in CEL_A:
        A[(r['b'], round(r['p'], 2))][r['s']] = r
T = collections.defaultdict(dict)
for f in (os.path.join(F55, 'B_decisivo.jsonl'), os.path.join(MV2, 'fina.jsonl')):
    for l in open(f, encoding='utf-8'):
        r = json.loads(l)
        if r.get('L', 101) == 101 and (r['b'], round(r['p'], 2)) in CEL:
            T[(r['b'], round(r['p'], 2), r['mu'])][r['s']] = r['t_alc']
ANC = {c: {s for s, r in A[c].items() if r['inicial'] == 'ancorou'} for c in CEL_A}

out('% (1) Tabela do teste decisivo: colônias que ancoram (das 400), mu * mediana(t_alc) nas seis taxas e a previsão')
for i, (b, p) in enumerate(CEL):
    rods = A[(b, p)]
    nf = np.mean([e[4] for r in rods.values() for e in r['eventos']])
    nal = np.array([r['n_alc'] for r in rods.values() if r['inicial'] == 'ancorou' and r['n_alc'] > 0])
    lin = []
    for j, mu in enumerate(MUS):
        t = np.array([x for s, x in T[(b, p, mu)].items() if x > 0 and s in ANC[(b, p)]])
        if len(t) < 11:
            lin.append('---'); continue
        g = np.random.default_rng([7, i, j])
        bs = [mu * np.median(g.choice(t, len(t))) for _ in range(1000)]
        e = (np.percentile(bs, 84) - np.percentile(bs, 16)) / 2
        lin.append(f'${v(mu * np.median(t))}({max(1, round(e * 100))})$')
    out(f'        ${v(b)}$ & ${v(p)}$ & ${len(ANC[(b, p)])}$ & ' + ' & '.join(lin) + f' & ${v(np.median(nal) / nf)}$ \\\\')

out('% (2) razão entre os produtos, com a faixa de 95% da reamostragem pareada (sementes 0 a 199)')
for i, (b, p) in enumerate(CEL):
    ss = [s for s in range(200) if s in ANC[(b, p)]]
    M = np.array([[T[(b, p, mu)][s] if T[(b, p, mu)][s] > 0 else np.nan for mu in MUS[:3]] for s in ss], float)
    g = np.random.default_rng([8, i])
    med = lambda m: np.nanmedian(m, axis=0) * np.array(MUS[:3])
    m0 = med(M); B = np.array([med(M[g.integers(0, len(M), len(M))]) for _ in range(3000)])
    q = [np.percentile(B[:, 0] / B[:, j], [2.5, 97.5]) for j in (1, 2)]
    mi = np.median(np.where(np.isnan(M), np.inf, M), axis=0) * np.array(MUS[:3])
    out(f'   b={b} p={p:.2f} ({len(ss)} sementes): 1e-4 / 3e-4 = {m0[0] / m0[1]:.2f} [{q[0][0]:.2f}, {q[0][1]:.2f}]   '
        f'1e-4 / 1e-3 = {m0[0] / m0[2]:.2f} [{q[1][0]:.2f}, {q[1][1]:.2f}]   '
        f'com as que não alcançam: {mi[0] / mi[1]:.2f} e {mi[0] / mi[2]:.2f}')

out('% (3) colônias que alcançam a borda sem mutação, das 400 de cada célula, e a mediana do tempo delas em cada taxa, em passos')
for b, p in CEL:
    sem = {s for s in A[(b, p)] if s not in ANC[(b, p)]}
    lin = []
    for mu in MUS:
        t = [x for s, x in T[(b, p, mu)].items() if x > 0 and s in sem]
        lin.append(f'{mu:.0e}: {np.median(t):.0f}' if len(t) > 10 else f'{mu:.0e}: ---')
    out(f'   b={b} p={p:.2f}: {len(sem)}   ' + '   '.join(lin))
    tod = [mu * np.median([x for x in T[(b, p, mu)].values() if x > 0]) for mu in MUS[:3]]
    out('        produto com todas as colônias juntas: ' + '   '.join(f'{mu:.0e}: {x:.2f}' for mu, x in zip(MUS, tod)))

out('% (4) razão previsto/medido, semente a semente: Eq. previsao-raro e estimador exato')
for b, p in CEL:
    rods = A[(b, p)]; ev = np.array([e for r in rods.values() for e in r['eventos']], float)
    nf = ev[:, 4].mean(); d = ev[:, 0] > 0
    for mu in MUS[:4]:
        q1, q2 = [], []
        for s, r in rods.items():
            tb = T[(b, p, mu)].get(s, -1)
            if r['inicial'] != 'ancorou' or r['n_alc'] <= 0 or tb <= 0:
                continue
            q1.append((r['n_alc'] / (mu * nf)) / tb)
            q2.append(sum(1.0 / (mu * e[4]) for e in r['eventos'][:r['n_alc']]) / tb)
        a, e = np.median(q1), np.median(q2); gt = mu * nf * d.mean() * ev[d, 1].mean()
        out(f'   b={b} p={p:.2f} mu={mu:.0e}: Gamma tau_a = {gt:.3f}   Eq. {a:.2f}   exato {e:.2f}   (exato / Eq. = {e / a:.2f})')

out('% (5a) correlação entre os avanços de mutações seguidas, dentro da realização (só as que alcançam, L = 101)')
for b, p in CEL_A:
    E_ = [np.array([e[3] if e[0] > 0 else 0.0 for e in r['eventos']]) for r in A[(b, p)].values()
          if r['inicial'] == 'ancorou' and r['n_alc'] >= 10]
    num = sum(((x[:-1] - x.mean()) * (x[1:] - x.mean())).sum() for x in E_); den = sum(((x - x.mean()) ** 2).sum() for x in E_)
    out(f'   b={b} p={p:.2f}: {num / den:.3f}  ({len(E_)} realizações)')
out('% (5b) correlação de postos entre n_alc e t_alc na mesma rede, em mu = 1e-3, e o desvio-padrão do acaso')
for i, (b, p) in enumerate(CEL):
    d = T[(b, p, 1e-3)]; par = [(r['n_alc'], d[s]) for s, r in A[(b, p)].items()
                                if r['inicial'] == 'ancorou' and r['n_alc'] > 0 and d.get(s, -1) > 0]
    x, y = posto(np.array([a for a, _ in par])), posto(np.array([t for _, t in par]))
    g = np.random.default_rng([9, i])
    nul = np.std([np.corrcoef(x, g.permutation(y))[0, 1] for _ in range(1000)])
    out(f'   b={b} p={p:.2f}: {np.corrcoef(x, y)[0, 1]:.2f}  (acaso: {nul:.2f}; {len(par)} sementes)')

arq = os.path.join(AQUI, 'resultados_verificacao', 'analise_h3_estimador.txt')
os.makedirs(os.path.dirname(arq), exist_ok=True)
open(arq, 'w', encoding='utf-8', newline='\n').write('\n'.join(SAIDA) + '\n')
print('  [gravado] resultados_verificacao/analise_h3_estimador.txt')
