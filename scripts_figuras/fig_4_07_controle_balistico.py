"""
Figura 4.7 — Controle balístico na rede sem buracos (controle_balistico.pdf).

Lê a série gravada pelo próprio motor (engine_v2.executar_simulacao), em
validacao_ampliada/balistico/.../data/L_201/log_semente_1.csv, gerada por
validacao_ampliada.py (parte "balistico"): colônia 9 x 9 de cooperadores num mar de desertores,
sem buracos, b = 1,07, epsilon = 1e-4, sem mutação, L = 201. Compara, dentro da janela de
validade geométrica (valido_geom = 1), com as expressões exatas do quadrado de lado n0 + 2t:

    R_g^2 = R^2 = [(n0 + 2t)^2 - 1]/6,   N_col = (n0 + 2t)^2,   ell_max = t,
    alpha_eff = d ln R_g^2 / d ln t = 4t(n0 + 2t) / [(n0 + 2t)^2 - 1].

Imprime os maiores desvios, citados na Seção 4.4.
"""
import glob
import os

import numpy as np
import pandas as pd

import estilo as E

E.aplicar()

N0 = 9
arq = glob.glob(os.path.join(E.AQUI, 'validacao_ampliada', 'balistico', '*', 'data', 'L_201', 'log_semente_1.csv'))
if not arq:
    raise SystemExit('falta a saída do controle balístico: python validacao_ampliada.py balistico')
d = pd.read_csv(arq[0], sep=';')
d = d[d.valido_geom == 1]
t = d.step.values.astype(float)
N = N0 + 2 * t
ex = (N ** 2 - 1) / 6
print(f'  janela válida: t = 0 a {int(t.max())}')
print(f'  maior |R_g^2 - exato| = {np.abs(d.rg2.values - ex).max():.1e};  maior |R^2 - exato| = '
      f'{np.abs(d.R2_origem.values - ex).max():.1e}')
print(f'  N_col = (n0 + 2t)^2 em todos os passos: {np.array_equal(d.N_col.values, (N ** 2).astype(int))};  '
      f'ell_max = t em todos os passos: {np.array_equal(d.ell_max.values, t.astype(int))}')
m = t > 0
lt, lr = np.log(t[m]), np.log(d.rg2.values[m])
a_sim = np.gradient(lr, lt)
a_ex = 4 * t[m] * N[m] / (N[m] ** 2 - 1)
print(f'  alpha_eff: t = 10 -> {a_sim[t[m] == 10][0]:.3f} (exato {a_ex[t[m] == 10][0]:.3f}); '
      f't = {int(t.max())} -> {a_sim[-1]:.3f} (exato {a_ex[-1]:.3f})')

fig, axs = E.figura(1, 3, altura=5.6)
a = axs[0]
a.loglog(t[m], d.rg2.values[m], 'o', ms=2.6, mfc='none', mew=0.7, color=E.AZUL, label=r'$R_g^2$ (simulação)')
a.loglog(t[m], d.R2_origem.values[m], '.', ms=1.8, color=E.VERMELHO, label=r'$R^2$ (simulação)')
a.loglog(t[m], ex[m], '-', lw=0.9, color=E.PRETO, label=r'$[(n_0+2t)^2-1]/6$')
a.set_xlabel(r'$t$'); a.set_ylabel('Tamanho quadrático')
a.set_title('(a) Raio de giração')
a.legend(loc='upper left', fontsize=E.TAM_ANOTACAO)

a = axs[1]
a.semilogx(t[m][1:-1], a_sim[1:-1], 'o', ms=2.4, mfc='none', mew=0.7, color=E.AZUL, label='simulação')
a.semilogx(t[m], a_ex, '-', lw=0.9, color=E.PRETO, label='exato')
a.axhline(2, color=E.CINZA_ESCURO, ls='--', lw=0.8)
a.text(1.2, 2.02, r'$\alpha_{\mathrm{eff}}=2$', fontsize=E.TAM_ANOTACAO, va='bottom')
a.set_ylim(0, 2.25)
a.set_xlabel(r'$t$'); a.set_ylabel(r'$\alpha_{\mathrm{eff}}=\mathrm{d}\ln R_g^2/\mathrm{d}\ln t$')
a.set_title('(b) Expoente efetivo')
a.legend(loc='lower right', fontsize=E.TAM_ANOTACAO)
E.virgula(a, eixos='y')

a = axs[2]
a.plot(t, d.ell_max.values, 'o', ms=2.0, mfc='none', mew=0.6, color=E.AZUL, label='simulação')
a.plot(t, t, '-', lw=0.9, color=E.PRETO, label=r'$\ell_{\max}=t$')
a.set_xlabel(r'$t$'); a.set_ylabel(r'$\ell_{\max}$')
a.set_title('(c) Frente química')
a.legend(loc='upper left', fontsize=E.TAM_ANOTACAO)
for a in axs:
    a.grid(ls=':')
E.salvar(fig, 'controle_balistico')
