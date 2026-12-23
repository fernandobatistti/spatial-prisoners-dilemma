"""
Seção 5.5, o evento raro e o teste decisivo de H3: figuras e tabelas (não simula).

    python fig_5_07_evento_raro_v2.py          # 1 a 3 min

Lê final_55_moore1_eps1e-05_n09/{A_evento_raro,B_decisivo,C_tamanho}.jsonl (final_55.py) e
mutacao_v2_moore1_eps1e-05_n09/fina.jsonl (mutacao_v2.py). Figuras (em ../figuras):
  raro_v2_locais.pdf     phi e tau_a contra p, um painel por b; L = 101 pontilhado, 201 tracejado.
  raro_v2_avalanches.pdf (a) distribuição acumulada complementar da massa ganha, por b;
                         (b) fração da massa total ganha carregada pelas maiores avalanches;
                         (c) a escada: o raio da colônia contra o número de mutações em realizações.
  raro_v2_decisivo.pdf   mu * mediana(t_alc) contra mu, nas oito células, com a previsão.
Tabelas impressas em LaTeX e gravadas em resultados_verificacao/fig_5_07_evento_raro_v2.txt: as
grandezas por célula; as avalanches; o excesso e o teste do culpado (sorteio independente das
avalanches medidas); o tamanho (parte C); o teste decisivo. O teste decisivo usa só as sementes em
que a frente ancora sem mutação, as mesmas da previsão, porque H3 trata da colônia aprisionada; as
incertezas dele saem de analise_h3_estimador.py.
"""
import json, os, collections
import numpy as np
import estilo as E

E.aplicar()
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
F55 = os.path.join(AQUI, 'final_55_moore1_eps1e-05_n09')
MV2 = os.path.join(AQUI, 'mutacao_v2_moore1_eps1e-05_n09')
CEL = {1.07: [0.40, 0.42, 0.44, 0.46], 1.45: [0.36, 0.38, 0.40, 0.42], 1.55: [0.16, 0.18, 0.20]}
CEL_B = [(1.07, 0.40), (1.07, 0.42), (1.07, 0.44), (1.45, 0.36), (1.45, 0.38), (1.45, 0.40), (1.55, 0.16), (1.55, 0.18)]
MUS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
rng = np.random.default_rng(11)


SAIDA = []


def out(s=''):
    """Imprime e guarda, para gravar em resultados_verificacao/."""
    print(s)
    SAIDA.append(s)


def jl(arq):
    for l in open(arq, encoding='utf-8'):
        if l.strip():
            yield json.loads(l)


def v(x, c=3):
    return f'${x:.{c}f}$'.replace('.', '{,}')


A = collections.defaultdict(list)
for r in jl(os.path.join(F55, 'A_evento_raro.jsonl')):
    A[(r['b'], round(r['p'], 2), r['L'])].append(r)
for k in A:
    A[k].sort(key=lambda r: r['s'])


def ev(rods):
    return np.array([e for r in rods for e in r['eventos']], float).reshape(-1, 6)


def boot_cel(rods, n=300):
    """incertezas de phi e tau_a reamostrando realizações inteiras (somas por realização)"""
    m = np.array([[len(r['eventos']), sum(e[0] > 0 for e in r['eventos']),
                   sum(e[1] for e in r['eventos'] if e[0] > 0)] for r in rods], float)
    ph, ta = [], []
    for _ in range(n):
        x = m[rng.integers(0, len(m), len(m))].sum(0)
        ph.append(x[1] / x[0]); ta.append(x[2] / x[1])
    return float(np.std(ph)), float(np.std(ta))


G = {}
out('% ---- Tabela: as grandezas por célula (parte A)')
for b, ps in CEL.items():
    for p in ps:
        for L in (101, 201):
            rs = A[(b, p, L)]
            a = ev(rs); d = a[:, 0] > 0
            anc = [r for r in rs if r['inicial'] == 'ancorou']
            nal = [r['n_alc'] for r in anc if r['n_alc'] > 0]
            G[(b, p, L)] = dict(phi=d.mean(), tau=a[d, 1].mean(), nf=a[:, 4].mean(), dN=a[d, 2], dr=a[d, 3],
                                nal=np.array(nal), anc=anc, frac=len(nal) / max(len(anc), 1), n=len(a))
            g = G[(b, p, L)]
            ep, et = boot_cel(rs)
            mus = 1 / (g['nf'] * g['phi'] * g['tau'])
            parte1 = (f'${g["phi"]:.3f}({round(ep * 1000):d})$ & ${g["tau"]:.2f}({round(et * 100):d})$ & '
                      f'${g["nf"]:.0f}$ & ').replace('.', '{,}')
            nmed = f'${np.median(g["nal"]):.0f}$' if len(nal) else '---'
            out(f'        {v(b, 2)} & {v(p, 2)} & ${L}$ & ${len(rs)}$ & ${g["n"]}$ & ' + parte1 +
                  f'${100 * g["frac"]:.0f}\\%$ & ' + nmed + f' & {v(mus * 1e3, 2)} \\\\')
out('% ---- Tabela: as avalanches (L = 101; avalanches que destravam)')
for b, ps in CEL.items():
    for p in ps:
        g = G[(b, p, 101)]; x = g['dN']; pos = np.sort(x[x > 0])[::-1]
        se = np.std([rng.choice(x, len(x)).mean() for _ in range(200)])
        top = pos[:max(1, int(0.01 * len(pos)))].sum() / pos.sum()
        out(f'        {v(b, 2)} & {v(p, 2)} & {v(np.median(x), 0)} & {v(np.percentile(x, 90), 0)} & '
              f'{v(np.percentile(x, 99), 0)} & ${x.mean():.1f}({round(se * 10):d})$ & {v(100 * np.mean(x < 0), 0)}\\% & '
              f'{v(100 * top, 0)}\\% \\\\'.replace('.', '{,}'))
out('% ---- Tabela: mutações até o alcance: medido, previsão ingênua e sorteio independente (L = 101)')
for b, ps in CEL.items():
    for p in ps:
        g = G[(b, p, 101)]
        # distância a percorrer em cada realização que alcança: a soma dos seus Delta r
        dist = [sum(e[3] for e in r['eventos'] if e[0] > 0) for r in g['anc'] if r['n_alc'] > 0]
        # o sorteio usa só as mutações das realizações que alcançam, para não misturar realizações
        # que nunca alcançam (que avançam menos por mutação) com as que alcançam
        a = ev([r for r in g['anc'] if r['n_alc'] > 0]); pool_d, pool_r = a[:, 0] > 0, a[:, 3]
        ingenua = np.median(dist) / (pool_d.mean() * pool_r[pool_d].mean())
        sorteio = []
        for dd in dist[:200]:
            acum, n = 0.0, 0
            while acum < dd and n < 20000:
                i = rng.integers(0, len(a)); n += 1
                if pool_d[i]:
                    acum += pool_r[i]
            sorteio.append(n)
        med = np.median(g['nal'])
        out(f'        {v(b, 2)} & {v(p, 2)} & ${med:.0f}$ & ${ingenua:.0f}$ & ${np.median(sorteio):.0f}$ & '
              f'{v(med / ingenua, 1)} & {v(med / np.median(sorteio), 1)} \\\\')
out('% ---- Tabela: o tamanho (parte C), eventos com N_f numa faixa comum, 300 primeiras mutações')
C = collections.defaultdict(list)
for r in jl(os.path.join(F55, 'C_tamanho.jsonl')):
    C[(r['b'], round(r['p'], 2))].append(r)
for (b, p), faixa in (((1.07, 0.44), (60, 120)), ((1.45, 0.38), (120, 200))):
    for L in (101, 201, 401):
        rs = A[(b, p, L)] if L < 401 else C[(b, p)]
        a = np.array([e for r in rs for e in r['eventos'][:300]], float).reshape(-1, 6)
        m = (a[:, 4] >= faixa[0]) & (a[:, 4] < faixa[1]); d = a[m, 0] > 0
        # incerteza: reamostragem das realizações, com as mutações de cada uma na faixa
        w = np.array([[len(x), (x[:, 0] > 0).sum(), x[x[:, 0] > 0, 1].sum()] for x in
                      (y[(y[:, 4] >= faixa[0]) & (y[:, 4] < faixa[1])] for y in
                       (np.array(r['eventos'][:300], float).reshape(-1, 6) for r in rs))], float)
        gb = np.random.default_rng([11, L]); bt = np.array([w[gb.integers(0, len(w), len(w))].sum(0) for _ in range(1000)])
        ep, et = np.std(bt[:, 1] / bt[:, 0]), np.std(bt[:, 2] / bt[:, 1])
        out(f'        {v(b, 2)} & {v(p, 2)} & ${faixa[0]}$ a ${faixa[1]}$ & ${L}$ & ${m.sum()}$ & ' +
            f'${d.mean():.3f}({round(ep * 1000):d})$ & ${a[m][d, 1].mean():.2f}({round(et * 100):d})$ \\\\'.replace('.', '{,}'))

# ------------------------------------------------------------------ o teste decisivo
T = collections.defaultdict(dict)
for r in jl(os.path.join(F55, 'B_decisivo.jsonl')):
    T[(r['b'], round(r['p'], 2), r['mu'])][r['s']] = r['t_alc']
for r in jl(os.path.join(MV2, 'fina.jsonl')):
    if r['L'] == 101 and (r['b'], round(r['p'], 2)) in CEL_B:
        T[(r['b'], round(r['p'], 2), r['mu'])][r['s']] = r['t_alc']
# só as colônias que ancoram sem mutação; as que alcançam a borda sem precisar dela estão em analise_h3_estimador.py
ANC = {(b, p): {r['s'] for r in G[(b, p, 101)]['anc']} for b, p in CEL_B}
out('% ---- Tabela: teste decisivo: colônias que ancoram, mu * mediana(t_alc) e a previsão mediana(n_alc)/<N_f>')
MT = {}
for b, p in CEL_B:
    g = G[(b, p, 101)]
    lin = []
    for mu in MUS:
        t = [x for s, x in T.get((b, p, mu), {}).items() if x > 0 and s in ANC[(b, p)]]
        MT[(b, p, mu)] = mu * np.median(t) if len(t) > 10 else np.nan
        lin.append(v(MT[(b, p, mu)], 2) if len(t) > 10 else '---')
    prev = np.median(g['nal']) / g['nf']; MT[(b, p, 'prev')] = prev
    out(f'        {v(b, 2)} & {v(p, 2)} & ${len(ANC[(b, p)])}$ & ' + ' & '.join(lin) + f' & {v(prev, 2)} \\\\')
out('% ---- Tabela: teste decisivo, Gamma tau_a e mediana (pareada) de previsto/medido')
for b, p in CEL_B:
    g = G[(b, p, 101)]
    nA = {r['s']: r['n_alc'] for r in g['anc'] if r['n_alc'] > 0}
    lin = []
    for mu in MUS[:4]:
        tb = T.get((b, p, mu), {}); ss = [s for s in nA if tb.get(s, -1) > 0]
        q = np.array([(nA[s] / (mu * g['nf'])) / tb[s] for s in ss])
        gt = mu * g['nf'] * g['phi'] * g['tau']
        lin.append(f'{v(gt, 3)} & {v(np.median(q), 2)}')
    out(f'        {v(b, 2)} & {v(p, 2)} & ' + ' & '.join(lin) + r' \\')

_txt = os.path.join(AQUI, 'resultados_verificacao', 'fig_5_07_evento_raro_v2.txt')
os.makedirs(os.path.dirname(_txt), exist_ok=True)
open(_txt, 'w', encoding='utf-8', newline='\n').write('\n'.join(SAIDA) + '\n')
print('  [gravado] resultados_verificacao/fig_5_07_evento_raro_v2.txt')

# ------------------------------------------------------------------ figuras
cores_b = {1.07: E.AZUL, 1.45: E.VERMELHO, 1.55: E.CINZA_ESCURO}
fig, axs = E.figura(1, 2, altura=5.6)
for b, ps in CEL.items():
    for L, ls in ((101, ':'), (201, '--')):
        axs[0].plot(ps, [G[(b, p, L)]['phi'] for p in ps], ls=ls, marker='o', ms=2.5, color=cores_b[b],
                    label=rf'$b={E.num(b, 2)}$' if L == 101 else None)
        axs[1].plot(ps, [G[(b, p, L)]['tau'] for p in ps], ls=ls, marker='o', ms=2.5, color=cores_b[b])
axs[0].set_ylabel(r'$\varphi$'); axs[1].set_ylabel(r'$\tau_a$')
for ax in axs:
    ax.set_xlabel(r'Fração de buracos $p$'); ax.grid(ls=':'); E.virgula(ax)
axs[0].legend(fontsize=E.TAM_ANOTACAO)
E.salvar(fig, 'raro_v2_locais')

fig, axs = E.figura(1, 3, altura=5.6)
for b, ps in CEL.items():
    for j, p in enumerate(ps):
        x = np.sort(G[(b, p, 101)]['dN']); x = x[x > 0]
        cc = 1 - np.arange(len(x)) / len(x)
        axs[0].loglog(x, cc, color=cores_b[b], lw=0.8, alpha=0.4 + 0.15 * j)
        s_ = np.sort(x)[::-1]; cum = np.cumsum(s_) / s_.sum()
        axs[1].semilogx(np.arange(1, len(s_) + 1) / len(s_), cum, color=cores_b[b], lw=0.8, alpha=0.4 + 0.15 * j)
axs[0].set_xlabel(r'Massa ganha $\Delta N_{\mathrm{col}}$'); axs[0].set_ylabel('fração das avalanches maiores')
axs[1].set_xlabel('fração das maiores avalanches'); axs[1].set_ylabel('fração da massa total ganha')
g = G[(1.07, 0.44, 101)]
for r in [x for x in g['anc'] if x['n_alc'] > 0][:6]:
    rr = np.concatenate([[0], np.cumsum([e[3] for e in r['eventos']])])
    axs[2].plot(np.arange(len(rr)), rr, lw=0.8)
axs[2].set_xlabel('mutações aplicadas'); axs[2].set_ylabel(r'avanço do raio')
axs[0].set_title('(a)'); axs[1].set_title('(b)'); axs[2].set_title(r'(c) $b=1{,}07$, $p=0{,}44$')
for ax in axs:
    ax.grid(ls=':'); E.virgula(ax)
E.salvar(fig, 'raro_v2_avalanches')

fig, ax = E.figura(1, 1, altura=8.0, largura=0.7)
mk = {1.07: 'o', 1.45: 's', 1.55: '^'}
for i, (b, p) in enumerate(CEL_B):
    y = [MT[(b, p, mu)] for mu in MUS]
    ax.loglog(MUS, y, marker=mk[b], ms=3, lw=0.9, color=cores_b[b], alpha=0.55 + 0.15 * (CEL[b].index(p) % 3),
              label=rf'$b={E.num(b, 2)}$, $p={E.num(p, 2)}$')
    ax.plot([MUS[0], MUS[2]], [MT[(b, p, 'prev')]] * 2, ls=':', color=cores_b[b], lw=0.8)
ax.set_xlabel(r'Taxa de mutação $\mu$'); ax.set_ylabel(r'$\mu\times$ mediana de $t_{\mathrm{alc}}$')
ax.grid(ls=':'); ax.legend(fontsize=5.5, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.18), frameon=False)
E.salvar(fig, 'raro_v2_decisivo')
