"""
Apêndice A (as duas cotas): o ajuste não linear direto de p_1/2(L) = p*_c + a L^(-psi)
contra a varredura em psi usada na dissertação, em b = 1,367.

    python verif_ajuste_nao_linear.py

Lê os dados do Experimento A (não simula). Calcula p_1/2(L) com as funções de
fig_5_01_03_limiar_dinamico.py, roda scipy.optimize.curve_fit a partir de vários pontos
iniciais e compara com a varredura em psi (extrapolar). Imprime também P_alc em p = 0,34 e
0,36 para b = 1,07, o território médio em p = 0,28 e 0,44, e a estimativa de
p*_c - p_1/2(infinito) sob a hipótese P_inf ~ A (p*_c - p)^beta com o beta = 5/36 da
percolação, calibrada pelo P_alc medido em p = 0,34 (todos citados no mesmo apêndice).
"""
import os
import sys
import warnings

import numpy as np
from scipy.optimize import curve_fit

warnings.filterwarnings('ignore')
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
src = open(os.path.join(AQUI, 'fig_5_01_03_limiar_dinamico.py'), encoding='utf-8').read()
A = {'__file__': os.path.join(AQUI, 'fig_5_01_03_limiar_dinamico.py'), '__name__': 'A'}
exec(compile(src.split('if __name__ == "__main__":')[0], 'fig_5_01_03', 'exec'), A)
dados = A['carregar'](A['PASTA'])

d = dados[1.07]
for p in (0.34, 0.36):
    print(f'  b = 1,07, p = {p}: P_alc = ' +
          ', '.join(f"{np.mean(d['alc'][(L, p)] == 1):.3f}" for L in d['Ls']) + '  (L = 51, 101, 201, 401)')

d = dados[1.367]
Ls = np.array(d['Ls'], float)
pm = np.array([A['meia_altura'](d['ps'], [np.mean(d['alc'][(L, p)] == 1) for p in d['ps']]) for L in d['Ls']])
f = lambda L, pc, a, x: pc + a * L ** (-x)
E = lambda pc, a, x: float(np.sum((pm - f(Ls, pc, a, x)) ** 2))
print('  b = 1,367: p_1/2(L) = ' + '; '.join(f'{v:.4f}' for v in pm) + f'  (média {pm.mean():.4f})')
pc, a, x = A['extrapolar'](Ls, pm)
print(f'  varredura em psi: p*_c = {pc:.4f}, a = {a:.2f}, psi = {x:.2f}, E = {E(pc, a, x):.2e}')
for p0 in [(pm.min(), 1.0, 1.0), (0.2, 10.0, 1.0), (0.2, 1.0, 3.0), (0.2, 10.0, 5.0)]:
    try:
        po, _ = curve_fit(f, Ls, pm, p0=p0, maxfev=20000)
        print(f'  curve_fit a partir de psi0 = {p0[2]:g}: p*_c = {po[0]:.4f}, a = {po[1]:.3g}, '
              f'psi = {po[2]:.3g}, E = {E(*po):.2e}')
    except Exception as e:
        print(f'  curve_fit a partir de psi0 = {p0[2]:g}: falhou ({e})')

d = dados[1.07]
for p in (0.28, 0.44):
    print(f'  b = 1,07, p = {p}: território médio = ' +
          ', '.join(f"{np.mean(d['frac'][(L, p)]):.3f}" for L in d['Ls']) + '  (L = 51, 101, 201, 401)')
import json
R = json.load(open(os.path.join(A['PASTA'], 'analise_resumo.json'), encoding='utf-8'))
pc = R['1.07']['pc']
P034 = np.mean(d['alc'][(401, 0.34)] == 1)
beta = 5 / 36
d0 = pc - 0.34
dmeio = d0 * (0.5 / P034) ** (1 / beta)
print(f'  estimativa com beta = 5/36: p*_c = {pc:.4f}, P(0,34) = {P034:.3f} -> p*_c - p_1/2(inf) = {dmeio:.1e}')
print(f'  (com amplitude A = 1, sem calibrar pelos dados: {2 ** (-1 / beta):.4f})')
