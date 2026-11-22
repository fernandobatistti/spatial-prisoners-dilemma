"""
Tabelas do Capítulo 4, impressas em LaTeX, prontas para o texto.

    python tab_4_tabelas.py

Lê apenas dados gravados (não simula):
    validacao_ampliada/validacao_300.csv   Tabela 4.2 (desfechos, 300 sementes por b)
    validacao_ampliada/tamanho_300.csv     Tabela 4.3 (tamanho finito)
    validacao_ampliada/tabela42_100.csv    Tabela 4.4 (as três leituras da Figura 9.2)
    validacao_ampliada/b170_1000.csv       Tabela 4.5 (b = 1,70, 1000 sementes)
    resultados_verificacao/periodos_atratores.json   Tabela 4.6 (períodos dos atratores)
    dados/benchmark_saida.txt              Tabela 4.7 (custo computacional)
Todas as gerações estão em validacao_ampliada.py, periodos_atratores.py e benchmark_engine.py.
Substitui tab_4_02_condicao_inicial.py.
"""
import json
import os
import re

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
VA = os.path.join(AQUI, 'validacao_ampliada')
INTERVALO = {1.07: '1/1', 1.155: '8/7', 1.183: '7/6', 1.225: '6/5', 1.29: '5/4', 1.367: '4/3',
             1.45: '7/5', 1.55: '3/2', 1.633: '8/5', 1.65: '8/5', 1.708: '5/3', 1.875: '7/4'}
FIM = {'1/1': '8/7', '8/7': '7/6', '7/6': '6/5', '6/5': '5/4', '5/4': '4/3', '4/3': '7/5', '7/5': '3/2',
       '3/2': '8/5', '8/5': '5/3', '5/3': '7/4', '7/4': '2/1'}


def v(x, c=3):
    return f'${x:.{c}f}$'.replace('.', '{,}')


def frac(s):
    return '$1$' if s == '1/1' else ('$2$' if s == '2/1' else f'${s}$')


def desfecho(r):
    if r.n_C_final == 0:
        return 'extincao'
    if r.n_C_final == 10 and r.mudaram_ultimo == 10:
        return 'caminhante'
    if r.rho_final < 0.01 and r.periodo == 1:
        return 'estatico'
    return 'cooperacao'


def titulo(t):
    print(f'\n% ---------------------------------------------------------------- {t}')


# ------------------------------------------------------------------ Tabela 4.2
titulo('Tabela 4.2: desfechos com 300 sementes por b')
d = pd.read_csv(os.path.join(VA, 'validacao_300.csv'), sep=';')
d['des'] = d.apply(desfecho, axis=1)
for b, g in d.groupby('b'):
    n = len(g)
    c = g[g.des == 'cooperacao'].rho_medio
    cont = {k: int((g.des == k).sum()) for k in ('extincao', 'estatico', 'caminhante', 'cooperacao')}
    i = INTERVALO[round(b, 3)]
    rc = f'{v(c.mean())}' if len(c) else '---'
    print(f'        {v(b, 3)} & {frac(i)}--{frac(FIM[i])} & {v(g.rho_medio.mean())} & {cont["extincao"]} & '
          f'{cont["estatico"]} & {cont["caminhante"]} & {cont["cooperacao"]} & {rc} \\\\')

# ------------------------------------------------------------------ Tabela 4.3
titulo('Tabela 4.3: tamanho finito')
t = pd.read_csv(os.path.join(VA, 'tamanho_300.csv'), sep=';')
t['des'] = t.apply(desfecho, axis=1)
for b in (1.65, 1.55):
    g = t[t.b == b]
    g100 = g[g.L == 100]
    nu100 = -np.log((g100.des == 'extincao').mean()) / 100 ** 2
    print(f'        % b = {b}: nu estimado só com L = 100 = {nu100:.3e}')
    for L in sorted(g.L.unique()):
        gl = g[g.L == L]
        c = gl[gl.des == 'cooperacao']
        prev = np.exp(-nu100 * L ** 2)
        ptxt = '---' if L == 100 else (r'$\approx0$' if prev < 1e-4 else v(prev, 3))
        pm = (gl.des == 'extincao').mean()
        print(f'        {v(b, 2)} & ${L}$ & {ptxt} & {v(pm, 3)} & {v(c.rho_medio.mean(), 4)} & '
              f'{v(gl.rho_medio.mean(), 4)} & {v(c.rho_dp.mean(), 4)} \\\\')

# ------------------------------------------------------------------ Tabela 4.4
titulo('Tabela 4.4: as três leituras da Figura 9.2 (100 sementes por célula)')
q = pd.read_csv(os.path.join(VA, 'tabela42_100.csv'), sep=';')
bs = sorted(q.b.unique())
for f, g in q.groupby('frac_C'):
    m = [v(g[g.b == b].rho_medio.mean()) for b in bs]
    e = [f'${int(round(100 * (g[g.b == b].n_C_final == 0).mean()))}\\%$' for b in bs]
    print(f'        ${int(round(100 * f))}\\%$ & ' + ' & '.join(m) + r' \\')
    print(f'        % extinção: ' + ' & '.join(e))
print('    % (bloco das extinções, na mesma ordem)')
for f, g in q.groupby('frac_C'):
    e = [f'${int(round(100 * (g[g.b == b].n_C_final == 0).mean()))}\\%$' for b in bs]
    print(f'        ${int(round(100 * f))}\\%$ & ' + ' & '.join(e) + r' \\')
ep = q.groupby(['frac_C', 'b']).rho_medio.agg(lambda x: x.std(ddof=1) / np.sqrt(len(x)))
print(f'    % maior erro padrão por linha: ' + ', '.join(f'{int(100 * f)}%: {ep[f].max():.3f}' for f in sorted(q.frac_C.unique())))

# ------------------------------------------------------------------ Tabela 4.5
titulo('Tabela 4.5: b = 1,70 com 1000 sementes')
e = pd.read_csv(os.path.join(VA, 'b170_1000.csv'), sep=';')
g0 = e[e.b == 1.70]
for f, g in g0.groupby('frac_C'):
    ext = int((g.n_C_final == 0).sum())
    est = int(((g.n_C_final > 0) & (g.periodo == 1)).sum())
    cic = len(g) - ext - est
    viv = g[g.n_C_final > 0].n_C_final
    print(f'        ${int(round(100 * f))}\\%$ & {ext} & {est} & {cic} & {v(viv.mean(), 0)} & {v(g.rho_medio.mean(), 4)} \\\\')
a = e[e.b == 1.70].sort_values(['frac_C', 'semente']).rho_medio.values
c = e[e.b == 1.708].sort_values(['frac_C', 'semente']).rho_medio.values
print(f'    % 1,70 e 1,708 iguais semente a semente: {np.array_equal(a, c)}; períodos dos ciclos: '
      f'{sorted(set(g0.periodo[g0.periodo > 1]))}')

# ------------------------------------------------------------------ Tabela 4.6
titulo('Tabela 4.6: períodos dos atratores (30 sementes, horizonte de 20 000 passos)')
P = json.load(open(os.path.join(AQUI, 'resultados_verificacao', 'periodos_atratores.json'), encoding='utf-8'))
for k in sorted(k for k in P if k.startswith('validacao_b')):
    b = float(k.split('_b')[1])
    s = P[k]
    per = [x['periodo'] for x in s if x['periodo']]
    sem = sum(1 for x in s if not x['periodo'])
    tr = [x['transiente'] for x in s if x['periodo']]
    if per:
        uni, cnt = np.unique(per, return_counts=True)
        lista = ', '.join(str(u) for u in uni)
        moda = int(uni[np.argmax(cnt)])
        print(f'        {v(b, 3)} & {lista} & ${moda}$ & ${sem}$ & ${int(np.median(tr))}$ \\\\')
    else:
        print(f'        {v(b, 3)} & --- & --- & ${sem}$ & --- \\\\')

# ------------------------------------------------------------------ Tabela 4.7
titulo('Tabela 4.7: custo computacional')
txt = open(os.path.join(AQUI, 'dados', 'benchmark_saida.txt'), encoding='utf-8').read()
lin = re.findall(r'^(invasão \(colônia\)|cond\. inicial aleat\.)\s+(\d+)\s+\d+\s+[\d.]+s\s+([\d.]+)\s+([\d.]+)', txt, re.M)
tab = {}
for prot, L, ms, ns in lin:
    tab.setdefault(int(L), {})[prot[:3]] = (float(ms), float(ns))
for L in sorted(tab):
    a, c = tab[L]['inv'], tab[L]['con']
    print(f'        ${L}$ & {v(a[0], 2)} & ${a[1]:.0f}$ & {v(c[0], 2)} & ${c[1]:.0f}$ & '
          f'${100 * (1 - c[0] / a[0]):.0f}\\%$ \\\\')
