"""
Figura 5.4 — Razões críticas decisivas (mecanismo_1_razoes.pdf).

Lê mecanismo_v1_moore1_eps1e-05_n09/mecanismo_resumo.json, gravado por
mecanismo_fronteira.py, imprime os números dos dois painéis (a porcentagem das mudanças decididas por cada
razão, a da Tabela 5.3, e a porcentagem das realizações em que cada razão decidiu ao menos uma mudança),
grava o que imprime em resultados_verificacao/fig_5_04_razoes_criticas.txt e desenha as ONZE razões da
Tabela 5.3, na mesma ordem --- inclusive
2/1, que decide de 13% a 30% das mudanças. (A versão anterior da figura omitia 2/1: a
tabela iterava sobre as razões de (1,2) mais 2/1, a figura só sobre as de (1,2).)
Não simula nada.
"""
import json
import os
from fractions import Fraction

import numpy as np

import estilo as E

E.aplicar()

ARQ = os.path.join(E.AQUI, 'mecanismo_v1_moore1_eps1e-05_n09', 'mecanismo_resumo.json')
d = json.load(open(ARQ))
bs = list(d)                                     # na ordem gravada: b crescente
RAZOES = sorted((Fraction(r) for r in d[bs[0]] if not r.startswith('_')))

# por razão: [decisões, realizações em que decidiu, sítios D, sítios C]; _totais = [nreal, nsit, ndec]
dec = {b: [100 * d[b][str(r)][0] / d[b]['_totais'][2] for r in RAZOES] for b in bs}
rea = {b: [100 * d[b][str(r)][1] / d[b]['_totais'][0] for r in RAZOES] for b in bs}

SAIDA = []


def out(s=''):
    """Imprime e guarda, para gravar em resultados_verificacao/."""
    print(s)
    SAIDA.append(s)


out("  % das mudanças de estratégia  (compare com a Tabela 5.3)")
out("  razão " + "".join(f"{'b=' + b:>9}" for b in bs))
for i, r in enumerate(RAZOES):
    out(f"  {str(r):>5} " + "".join(f"{dec[b][i]:9.2f}" for b in bs))
cinco = [RAZOES.index(Fraction(*f)) for f in ((3, 2), (2, 1), (4, 3), (5, 3), (5, 4))]
out("  demais (<= 1 ou > 2): " + "  ".join(f"{100 - sum(dec[b]):.2f}%" for b in bs))
out("  3/2+2/1+4/3+5/3+5/4: " + "  ".join(f"{sum(dec[b][i] for i in cinco):.1f}%" for b in bs))
out("  % das realizações em que a razão decidiu ao menos uma mudança (painel de baixo; "
    + ", ".join(f"b={b}: {d[b]['_totais'][0]}" for b in bs) + " realizações)")
out("  razão " + "".join(f"{'b=' + b:>9}" for b in bs))
for i, r in enumerate(RAZOES):
    out(f"  {str(r):>5} " + "".join(f"{rea[b][i]:9.1f}" for b in bs))

# ------------------------------------------------------------------ barras de erro
# acima: bootstrap sobre as sementes (as mudanças de uma mesma semente são correlacionadas);
# abaixo: intervalo de Wilson com zeta = 1 para a proporção de sementes.
import glob
from collections import Counter
PASTA = os.path.dirname(ARQ)
rng = np.random.default_rng(7)
err_dec = {}
for b in bs:
    sem = []                                    # por semente: contagem por razão e total
    for f in glob.glob(os.path.join(PASTA, f'mecanismo_b{float(b):.4f}.json')):
        dd = json.load(open(f))
        for k, ent in dd.items():
            if k.startswith('_'):
                continue
            for dec_s in ent['decisivas']:
                c = Counter()
                for K, Mm, n in dec_s:
                    if Mm > 0 and K >= 0:
                        c[Fraction(int(K), int(Mm))] += n
                sem.append(c)
    cont = np.array([[c[r] for r in RAZOES] for c in sem], float)
    tot = np.array([sum(c.values()) for c in sem], float)
    bs_ = []
    for _ in range(1000):
        idx = rng.integers(0, len(sem), len(sem))
        bs_.append(100 * cont[idx].sum(0) / tot[idx].sum())
    lo, hi = np.percentile(bs_, [16, 84], axis=0)
    err_dec[b] = (np.array(dec[b]) - lo, hi - np.array(dec[b]))


def wilson(ph, n, z=1.0):
    ph = np.asarray(ph) / 100
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (ph - (c - h)), 100 * ((c + h) - ph)


err_rea = {b: wilson(rea[b], d[b]['_totais'][0]) for b in bs}
out('  maior semilargura (pontos percentuais): mudanças ' +
    ', '.join(f"b={b}: {max(np.max(err_dec[b][0]), np.max(err_dec[b][1])):.2f}" for b in bs))
out('  maior semilargura (pontos percentuais): sementes ' +
    ', '.join(f"b={b}: {max(np.max(err_rea[b][0]), np.max(err_rea[b][1])):.1f}" for b in bs))
_txt = os.path.join(E.AQUI, 'resultados_verificacao', 'fig_5_04_razoes_criticas.txt')
os.makedirs(os.path.dirname(_txt), exist_ok=True)
open(_txt, 'w', encoding='utf-8').write('\n'.join(SAIDA) + '\n')
print('  [gravado] resultados_verificacao/fig_5_04_razoes_criticas.txt')

x = np.arange(len(RAZOES))
larg = 0.82 / len(bs)
cores = E.serie(len(bs))
fig, axs = E.figura(2, 1, altura=11.0, sharex=True)
for i, (b, cor) in enumerate(zip(bs, cores)):
    for ax, v, er in ((axs[0], dec[b], err_dec[b]), (axs[1], rea[b], err_rea[b])):
        xb = x + (i - (len(bs) - 1) / 2) * larg
        ax.bar(xb, v, width=larg, color=cor, edgecolor=E.PRETO, lw=0.25,
               label=rf'$b={E.num(float(b), 3)}$')
        ax.errorbar(xb, v, yerr=[er[0], er[1]], fmt='none', ecolor=E.PRETO, elinewidth=0.6,
                    capsize=0.8)
from matplotlib.ticker import MultipleLocator
axs[0].yaxis.set_major_locator(MultipleLocator(5))
axs[1].yaxis.set_major_locator(MultipleLocator(10))
axs[1].set_ylim(0, 103)
for ax in axs:
    ax.grid(axis='y', ls=':')
    E.virgula(ax, eixos='y')
axs[0].set_ylabel(r'\% das mudanças de estratégia')
axs[1].set_ylabel(r'\% das realizações')
axs[1].set_xticks(x)
axs[1].set_xticklabels([rf'$\dfrac{{{r.numerator}}}{{{r.denominator}}}$' for r in RAZOES])
axs[1].set_xlabel(r'Razão crítica $\hat{b}_i=\hat{k}_i/\hat{m}_i$')
axs[0].legend(ncol=len(bs), loc='lower center', bbox_to_anchor=(0.5, 1.0), columnspacing=0.8)
E.salvar(fig, 'mecanismo_1_razoes')
