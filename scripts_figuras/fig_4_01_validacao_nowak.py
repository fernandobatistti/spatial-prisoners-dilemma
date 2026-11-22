"""
Figura 4.1 — Validação com condição inicial aleatória (validacao_rho_b.pdf).

Lê validacao_ampliada/validacao_300.csv, gerado por validacao_ampliada.py (parte "validacao"):
300 sementes por valor de b, L = 100 sem buracos, metade de cooperadores, epsilon = 1e-4, sem
mutação, 2000 passos; rho_medio é a média de rho_C nos 500 passos finais. Cada semente é
classificada pelo estado final:

    extinção                 nenhum cooperador;
    aglomerados estáticos    cooperadores, mas menos de 1 % da rede e estado parado (período 1);
    caminhante               exatamente 10 cooperadores, todos mudando de lugar a cada passo;
    cooperação               os demais (dominância ou coexistência dinâmica).

Os painéis (c) a (e) leem validacao_ampliada/tamanho_300.csv (parte "tamanho"): b = 1,55 e
1,65, L = 50, 100, 200 e 400, 300 sementes em cada L. A probabilidade de extinção é ajustada,
por máxima verossimilhança binomial, à lei P_ext(L) = exp(-nu L^2).

Imprime todos os números citados na Seção 4.2.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

import estilo as E

E.aplicar()

LIM = [(8/7, '8/7'), (7/6, '7/6'), (6/5, '6/5'), (5/4, '5/4'), (4/3, '4/3'), (7/5, '7/5'),
       (3/2, '3/2'), (8/5, '8/5'), (5/3, '5/3'), (7/4, '7/4')]


def desfecho(r):
    if r.n_C_final == 0:
        return 'extincao'
    if r.n_C_final == 10 and r.mudaram_ultimo == 10:
        return 'caminhante'
    if r.rho_final < 0.01 and r.periodo == 1:
        return 'estatico'
    return 'cooperacao'


d = pd.read_csv(os.path.join(E.AQUI, 'validacao_ampliada', 'validacao_300.csv'), sep=';')
d['des'] = d.apply(desfecho, axis=1)
bs = np.array(sorted(d.b.unique()))
n = d.groupby('b').size().values
med = d.groupby('b').rho_medio.mean().values
ep = (d.groupby('b').rho_medio.std() / np.sqrt(n)).values
frac = {k: d.groupby('b').des.apply(lambda x, k=k: (x == k).mean()).values
        for k in ('extincao', 'estatico', 'caminhante', 'cooperacao')}
coop = d[d.des == 'cooperacao'].groupby('b').rho_medio
med_c = coop.mean().reindex(bs).values
ep_c = (coop.std() / np.sqrt(coop.size())).reindex(bs).values
dp_rel = (coop.std() / coop.mean()).reindex(bs).values

print(f"  {n[0]} sementes por b")
print("  b       rho (todas)        extinção  estáticos  caminhante  cooperação   rho (cooperação)   dp/média")
for i, x in enumerate(bs):
    txt = f"{med_c[i]:.4f} +- {ep_c[i]:.4f}" if np.isfinite(med_c[i]) else "-"
    print(f"  {x:.3f}   {med[i]:.4f} +- {ep[i]:.4f}   {frac['extincao'][i]:6.1%}   {frac['estatico'][i]:6.1%}"
          f"   {frac['caminhante'][i]:6.1%}   {frac['cooperacao'][i]:6.1%}   {txt}   {dp_rel[i]:.3f}")
e = d[d.des == 'estatico']
for x, g in e.groupby('b'):
    print(f"  b = {x}: {len(g)} sementes com aglomerados estáticos, de {g.n_C_final.min()} a "
          f"{g.n_C_final.max()} cooperadores (média {g.n_C_final.mean():.1f})")
a1 = d[d.b == 1.633].sort_values('semente').rho_medio.values
a2 = d[d.b == 1.65].sort_values('semente').rho_medio.values
print(f"  b = 1,633 e 1,650 (mesmo intervalo 8/5 a 5/3) iguais semente a semente: {np.array_equal(a1, a2)}")
a1 = d[d.b == 1.708].sort_values('semente').rho_medio.values
print(f"  sementes sem ciclo em 2000 passos, por b: "
      + ', '.join(f'{x}: {int((g.periodo == 0).sum())}' for x, g in d.groupby('b')))

# ------------------------------------------------------------------ tamanho finito
t = pd.read_csv(os.path.join(E.AQUI, 'validacao_ampliada', 'tamanho_300.csv'), sep=';')
t['des'] = t.apply(desfecho, axis=1)
TAM = {}
for x, g in t.groupby('b'):
    r = g.groupby('L').agg(n=('semente', 'size'), k=('des', lambda v: int((v == 'extincao').sum())),
                           cam=('des', lambda v: int((v == 'caminhante').sum()))).reset_index()

    def nll(nu, r=r):
        P = np.clip(np.exp(-nu * r.L.values ** 2), 1e-300, 1 - 1e-15)
        return -np.sum(r.k * np.log(P) + (r.n - r.k) * np.log(1 - P))
    nu = minimize_scalar(nll, bounds=(1e-7, 1e-2), method='bounded').x
    hh = nu * 1e-3
    ep_nu = 1 / np.sqrt((nll(nu + hh) - 2 * nll(nu) + nll(nu - hh)) / hh ** 2)
    cg = g[g.des == 'cooperacao']
    linhas = []
    for L in sorted(g.L.unique()):
        gl, cl = g[g.L == L], cg[cg.L == L]
        linhas.append(dict(L=L, n=len(gl), k=int((gl.des == 'extincao').sum()),
                           cam=int((gl.des == 'caminhante').sum()),
                           rho_c=cl.rho_medio.mean(), ep_c=cl.rho_medio.std() / np.sqrt(len(cl)),
                           rho_t=gl.rho_medio.mean(), ep_t=gl.rho_medio.std() / np.sqrt(len(gl)),
                           sig=cl.rho_dp.mean()))
    TAM[x] = (nu, ep_nu, pd.DataFrame(linhas))
    print(f"\n  tamanho finito, b = {x}: nu = {nu:.3e} +- {ep_nu:.1e} (1/nu = {1 / nu:.0f} sítios, "
          f"uma área de {np.sqrt(1 / nu):.0f} x {np.sqrt(1 / nu):.0f})")
    for _, q in TAM[x][2].iterrows():
        print(f"    L = {int(q.L):3d}: extinção {int(q.k):3d}/{int(q.n)} = {q.k / q.n:.3f} "
              f"(lei: {np.exp(-nu * q.L ** 2):.4f}); caminhantes {int(q.cam)}; rho (cooperação) "
              f"{q.rho_c:.5f} +- {q.ep_c:.5f}; rho (todas) {q.rho_t:.4f} +- {q.ep_t:.4f}; "
              f"flutuação temporal {q.sig:.5f}")
    if x > 1.6:
        r100 = r[r.L == 100].iloc[0]
        nu100 = -np.log(r100.k / r100.n) / 100 ** 2
        print(f"    previsão feita só com L = 100 (nu = {nu100:.3e}): L = 50 -> {np.exp(-nu100 * 2500):.3f}, "
              f"L = 200 -> {np.exp(-nu100 * 40000):.4f}")
    else:
        r100 = r[r.L == 100].iloc[0]
        nu100 = -np.log(r100.k / r100.n) / 100 ** 2
        print(f"    previsão feita só com L = 100 (nu = {nu100:.3e}): L = 50 -> {np.exp(-nu100 * 2500):.3f}")

fig = plt.figure(figsize=(E.LARGURA, 17.6 * E.CM))
gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1])
axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0])]

a = axs[0]
for x, lab in LIM:
    a.axvline(x, color='#e0e0e0', lw=0.7, zorder=0)
    a.text(x, 0.015, rf'$\tfrac{{{lab.split("/")[0]}}}{{{lab.split("/")[1]}}}$', ha='center',
           va='bottom', fontsize=E.TAM_ANOTACAO, color=E.CINZA_ESCURO)
rng = np.random.default_rng(0)
a.plot(d.b + rng.normal(0, 0.005, len(d)), d.rho_medio, 'o', ms=1.4, mew=0, color=E.CINZA,
       alpha=0.4, zorder=1, label='sementes individuais')
a.errorbar(bs, med, yerr=ep, fmt='o-', ms=3, color=E.AZUL, zorder=3, label=f'média ({n[0]} sementes)')
a.plot(bs, med_c, 's--', ms=2.8, color=E.VERMELHO, zorder=2, label='média (cooperação)')
a.axhline(0.30, color=E.PRETO, ls=':', lw=0.9, zorder=0)
a.text(1.0, 0.32, r'$\rho_{\mathsf{C}}\approx0{,}30$', fontsize=E.TAM_ANOTACAO)
a.set_xlabel(r'Tentação $b$')
a.set_ylabel(r'Fração estacionária $\rho_{\mathsf{C}}$')
a.set_xlim(0.98, 1.95); a.set_ylim(-0.03, 1.03)
a.set_title(r'(a) Condição inicial aleatória ($L=100$, $\rho_{\mathsf{C}}(0)=0{,}5$)')
a.legend(loc='center left')
a.grid(ls=':')
E.virgula(a)

b_ = axs[1]
w = 0.022
base = np.zeros(len(bs))
for k, cor, rot in (('extincao', E.VERMELHO, 'extinção'), ('estatico', E.VERMELHO_MEDIO, 'aglomerados estáticos'),
                    ('caminhante', E.CINZA, 'caminhante'), ('cooperacao', E.AZUL, 'cooperação')):
    b_.bar(bs, frac[k], width=w, bottom=base, color=cor, edgecolor=E.PRETO, lw=0.3, label=rot)
    base += frac[k]
for x in (8/5, 5/3):
    b_.axvline(x, color=E.CINZA_ESCURO, lw=0.8, ls='--')
topo = b_.secondary_xaxis('top')                      # os rótulos das linhas, fora do gráfico
topo.set_xticks([8/5, 5/3])
topo.set_xticklabels([r'$\tfrac{8}{5}$', r'$\tfrac{5}{3}$'], fontsize=E.TAM_NUMERO)
topo.tick_params(length=2, pad=1)
for rot, ha in zip(topo.get_xticklabels(), ('right', 'left')):
    rot.set_horizontalalignment(ha)
b_.set_xlabel(r'Tentação $b$')
b_.set_ylabel(r'Fração das sementes')
b_.set_xlim(0.98, 1.95); b_.set_ylim(0, 1.42)
b_.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
b_.set_title(r'(b) Estado final de cada semente', pad=13)
b_.legend(loc='upper left', ncol=2, fontsize=E.TAM_ANOTACAO, framealpha=0.95,
          handlelength=1.0, columnspacing=0.8, borderaxespad=0.3)
E.virgula(b_)

CORB = {1.55: E.AZUL, 1.65: E.VERMELHO}
ROT = {1.55: r'$\Tent=1{,}55$', 1.65: r'$\Tent=1{,}65$'}
c_, d_, e_ = (fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1]))
L2 = np.linspace(0, 45000, 200)
for x, (nu, ep_nu, q) in TAM.items():
    P = q.k / q.n
    epP = np.sqrt(np.maximum(P * (1 - P), 1e-12) / q.n)
    pos = q.k > 0
    c_.errorbar(q.L[pos] ** 2, P[pos], yerr=epP[pos], fmt='o', ms=3, color=CORB[x], label=ROT[x].replace(r'\Tent', 'b'))
    z = (~pos) & (q.L <= 200)                    # sem nenhuma extinção (L = 400 fica fora do eixo)
    c_.plot(q.L[z] ** 2, np.full(z.sum(), 1.5e-3), 'v', ms=3, mfc='none', color=CORB[x])
    c_.plot(L2, np.exp(-nu * L2), '-', lw=0.8, color=CORB[x])
    d_.errorbar(q.L, q.rho_c, yerr=q.ep_c, fmt='o-', ms=3, color=CORB[x], lw=0.8)
    d_.errorbar(q.L, q.rho_t, yerr=q.ep_t, fmt='s--', ms=2.6, mfc='none', color=CORB[x], lw=0.8)
    e_.loglog(q.L, q.sig, 'o-', ms=3, color=CORB[x], lw=0.8)
c_.set_yscale('log'); c_.set_ylim(1e-3, 1.5)
c_.set_xlabel(r'$L^2$'); c_.set_ylabel(r'$P_{\mathrm{ext}}$')
c_.set_title(r'(c) Extinção e $\mathrm{e}^{-\nu L^2}$')
c_.legend(loc='upper right', fontsize=E.TAM_ANOTACAO)
c_.set_xlim(0, 45000); c_.set_xticks([2500, 10000, 40000]); c_.set_xticklabels([r'$50^2$', r'$100^2$', r'$200^2$'])
d_.set_xscale('log'); d_.set_xticks([50, 100, 200, 400]); d_.set_xticklabels(['50', '100', '200', '400'])
d_.minorticks_off()
d_.axhline(0.30, color=E.PRETO, ls=':', lw=0.8)
d_.plot([], [], 'o-', ms=3, color=E.CINZA_ESCURO, lw=0.8, label='cooperação')
d_.plot([], [], 's--', ms=2.6, mfc='none', color=E.CINZA_ESCURO, lw=0.8, label='todas')
d_.set_xlabel(r'$L$'); d_.set_ylabel(r'$\rho_{\mathsf{C}}$'); d_.set_ylim(0, 1)
d_.set_title(r'(d) Fração estacionária')
d_.legend(loc='center right', fontsize=E.TAM_ANOTACAO)
LL = np.array([50, 400])
e_.loglog(LL, 0.0045 * 400 / LL, ':', lw=0.9, color=E.PRETO)
e_.text(120, 0.0045 * 400 / 120 * 1.25, r'$\propto 1/L$', fontsize=E.TAM_ANOTACAO)
e_.set_xticks([50, 100, 200, 400]); e_.set_xticklabels(['50', '100', '200', '400'])
e_.minorticks_off()
e_.set_xlabel(r'$L$'); e_.set_ylabel(r'$\sigma_t(\rho_{\mathsf{C}})$')
e_.set_title(r'(e) Flutuação temporal')
for ax in (c_, d_, e_):
    ax.grid(ls=':')
E.virgula(d_)
E.salvar(fig, 'validacao_rho_b')
