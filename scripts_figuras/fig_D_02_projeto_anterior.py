"""
Figura D.2 — As análises da V4, versão anterior deste trabalho (projeto_anterior.pdf).

Lê a saída do engine ANTIGO (diagnostico/engine.py, o motor da V4, sem
nenhuma alteração), gerada por diagnostico/run_projeto_anterior.py:

    diagnostico/b1.20_mutC0.0001_mutD0.0001_pbur0.407_pcoop0.000_vizmoore_upd1.00_prof1_toroide/
        data/L_201/log_semente_44.csv

e refaz, com as MESMAS regras do plotter antigo (diagnostico/plotter_fases_analise.py), as três
análises que a V4 apresentava, sobre a série inteira (20000 passos, a configuração
da época) e também sobre os seus primeiros 4000 passos, para mostrar que os resultados dependiam
da duração da série:

    (a) R_g^2 do aglomerado rastreado contra t, com o ajuste por "regimes": R1 vai até o mínimo
        da curva suavizada (média móvel de 30 passos) mais 2 % da duração da série; R2 vai daí
        até o platô (média móvel de 50 passos acima de 98 % do máximo) ou até a primeira marca
        de percolação; cada trecho é ajustado por regressão linear em log-log;
    (b) o deslocamento quadrático médio (MSD) do centro de massa do aglomerado rastreado;
    (c) a distribuição de "avalanches": descartam-se os 20 % iniciais da série de atividade, e
        cada avalanche é um trecho em que a atividade fica acima da mediana desse resto, com
        tamanho igual à soma do excesso; ajuste por máxima verossimilhança (pacote powerlaw,
        discrete=True) e comparação com a log-normal pela razão de verossimilhança.

Imprime os números citados no Apêndice D e confere que a trajetória do engine antigo é a mesma
do engine_v2 (diagnostico/run_v2.py) e a dos dados da Figura D.3 (diagnostico/diag_s44.npz).
Precisa do pacote powerlaw (pip install powerlaw), o mesmo que o plotter antigo usava.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import linregress

import estilo as E

try:
    import powerlaw
except ImportError:
    raise SystemExit('falta o pacote powerlaw (o mesmo da V4): pip install powerlaw')

E.aplicar()

DIAG = os.path.join(E.AQUI, 'diagnostico')
EXP = 'b1.20_mutC0.0001_mutD0.0001_pbur0.407_pcoop0.000_vizmoore_upd1.00_prof1_toroide'
CSV = os.path.join(DIAG, EXP, 'data', 'L_201', 'log_semente_44.csv')
PASTA_V2 = os.environ.get('PASTA_V2', E.AQUI)
if not os.path.exists(CSV):
    raise SystemExit(f'falta {CSV}\nrode antes: python diagnostico/run_projeto_anterior.py')

df = pd.read_csv(CSV, sep=None, engine='python').apply(pd.to_numeric, errors='coerce')

def analise_antiga(dfx):
    """As análises do plotter antigo sobre uma série (as mesmas regras, passo a passo)."""
    d = dfx.groupby('step').mean(numeric_only=True).reset_index()        # como no plotter antigo
    t, rg2 = d['step'].values, d['rg2'].values
    perc = (d['percola_x'].values > 0.5) | (d['percola_y'].values > 0.5)
    m = (t > 0) & ~np.isnan(rg2) & (rg2 > 0)
    tv, rv, pv = t[m], rg2[m], perc[m]
    i0 = int(np.argmin(np.convolve(rv, np.ones(30) / 30, mode='same')) + int(len(rv) * 0.02))
    ip = np.where(pv)[0]
    if len(ip):
        i1 = int(ip[0])
    else:
        k = np.convolve(rv, np.ones(50) / 50, mode='same')
        i1 = int(np.argmax(k >= 0.98 * k.max()))
        i1 = len(rv) if i1 < len(rv) * 0.1 else i1
    f1 = linregress(np.log10(tv[:i0]), np.log10(rv[:i0]))
    f2 = linregress(np.log10(tv[i0:i1]), np.log10(rv[i0:i1]))
    atv = dfx['atividade'].values
    atv = atv[int(len(atv) * 0.20):]
    mediana = np.median(atv)
    tam, cur = [], 0.0
    for a in atv:
        if a > mediana:
            cur += a - mediana
        elif cur > 0:
            tam.append(cur)
            cur = 0.0
    if cur > 0:
        tam.append(cur)
    tam = np.array(tam)
    fit = powerlaw.Fit(tam, discrete=True, verbose=False)
    R, p = fit.distribution_compare('power_law', 'lognormal', normalized_ratio=True)
    return dict(d=d, tv=tv, rv=rv, i0=i0, i1=i1, f1=f1, f2=f2, tam=tam, fit=fit, R=R, p=p,
                mediana=mediana, saltos=int(dfx['salto_identidade'].sum()), n=len(dfx))


def relatorio(r, rotulo):
    tv, i0, i1, f1, f2, fit = r['tv'], r['i0'], r['i1'], r['f1'], r['f2'], r['fit']
    print(f'  {rotulo}: {r["n"]} passos')
    print(f'    R1: t = {int(tv[0])} a {int(tv[i0 - 1])} (o fim é 2 % da duração da série), '
          f'alfa1 = {f1.slope:.3f} ± {f1.stderr:.3f}, R^2 = {f1.rvalue ** 2:.2f}')
    print(f'    R2: t = {int(tv[i0])} a {int(tv[i1 - 1])}, alfa2 = {f2.slope:.3f} ± {f2.stderr:.3f}, '
          f'R^2 = {f2.rvalue ** 2:.2f}')
    print(f'    avalanches: {len(r["tam"])} (mediana da atividade {r["mediana"]:g}); tau = '
          f'{fit.power_law.alpha:.3f} ± {fit.power_law.sigma:.3f}, s_min = {fit.power_law.xmin:g}; '
          f'contra a log-normal: R = {r["R"]:.3f}, p = {r["p"]:.3f}')
    print(f'    trocas de identidade do aglomerado rastreado (salto_identidade): {r["saltos"]}')


# a série inteira (a configuração da época) e, para mostrar a dependência com a duração, os
# primeiros 4000 passos da mesma realização
r = analise_antiga(df)
r4 = analise_antiga(df[df['step'] <= 4000])
d, tv, rv, i0, i1, f1, f2, tam, fit = (r[k] for k in ('d', 'tv', 'rv', 'i0', 'i1', 'f1', 'f2', 'tam', 'fit'))
t, msd = d['step'].values, d['msd'].values

# ------------------------------------------------------------------ conferências e números
relatorio(r, 'série completa')
relatorio(r4, 'primeiros 4000 passos da mesma série')
nC_antigo = np.rint(d['frac_c'].values * 201 ** 2).astype(int)
cand = glob.glob(os.path.join(PASTA_V2, 'v2_b1.2000_eps0.01_mutC0.0001_mutD0.0001_pbur0.4073*',
                              'data', 'L_201', 'log_semente_44.csv'))
if cand:
    v = pd.read_csv(cand[0], sep=None, engine='python').set_index('step')
    nC_v2 = np.rint(v['frac_c'].reindex(t).values * 201 ** 2).astype(int)
    print(f'  mesma trajetória que o engine_v2 (cooperadores, passo a passo): {np.array_equal(nC_antigo, nC_v2)}')
z = os.path.join(DIAG, 'diag_s44.npz')
if os.path.exists(z):
    zz = np.load(z)
    n = len(t)
    print(f'  mesma trajetória que os dados da Figura D.3: {np.array_equal(nC_antigo, zz["n_C"][:n])}; '
          f'mesmo R_g^2 antigo: {np.allclose(d["rg2"].values, zz["rg2"][:n], equal_nan=True)}')

# ------------------------------------------------------------------ figura
fig, axs = E.figura(1, 3, altura=6.2)
a = axs[0]
a.loglog(tv[:i0], rv[:i0], '.', ms=1.6, color=E.CINZA, label='R1')
a.loglog(tv[i0:i1], rv[i0:i1], '.', ms=1.6, color=E.PRETO, label='R2')
a.loglog(tv[:i0], 10 ** f1.intercept * tv[:i0] ** f1.slope, color=E.AZUL, lw=1.1, ls='--',
         label=rf'$\alpha_1={E.num(round(f1.slope, 2))}$')
a.loglog(tv[i0:i1], 10 ** f2.intercept * tv[i0:i1] ** f2.slope, color=E.VERMELHO, lw=1.3,
         label=rf'$\alpha_2={E.num(round(f2.slope, 2))}$')
a.axvline(tv[i0], color=E.PRETO, ls=':', lw=0.8)
a.set_title(r'(a) $R_g^2$ e os regimes ajustados')
a.set_xlabel(r'$t$'); a.set_ylabel(r'$R_g^2$')
a.legend(loc='lower right', fontsize=E.TAM_ANOTACAO, handlelength=1.4)

a = axs[1]
ok = msd > 0
a.loglog(t[ok], msd[ok], '.', ms=1.4, color=E.VERMELHO, label='MSD do centro de massa')
a.loglog(tv, rv, '.', ms=1.0, color=E.AZUL, label=r'$R_g^2$')
a.set_title('(b) MSD do centro de massa')
a.set_xlabel(r'$t$'); a.set_ylabel('Tamanho quadrático')
a.legend(loc='lower right', fontsize=E.TAM_ANOTACAO, handlelength=1.0)

a = axs[2]
fit.plot_ccdf(ax=a, color=E.PRETO, marker='o', ms=2.5, ls='none', label='dados')
fit.power_law.plot_ccdf(ax=a, color=E.VERMELHO, ls='--', lw=1.1,
                        label=rf'$\tau={E.num(round(fit.power_law.alpha, 2))}$')
a.set_title(f'(c) {len(tam)} avalanches (definição antiga)')
a.set_xlabel(r'Tamanho $s$'); a.set_ylabel(r'$P(S\ge s)$')
a.legend(loc='lower left', fontsize=E.TAM_ANOTACAO, handlelength=1.4)
for a in axs:
    a.grid(which='major', ls=':')
E.salvar(fig, 'projeto_anterior')
