"""
Seção 5.4, o regime de ruído: figuras e tabelas a partir de mutacao_v2.py (não simula).

    python fig_5_06_mutacao_v2.py

Figuras (em ../figuras):
  mutacao_v2_alcance.pdf   P_alc contra p, um painel por b; cores: mu; cheio: L = 101; tracejado: L = 201.
  mutacao_v2_diagrama.pdf  fração das realizações que alcançam antes de qualquer nucleação, no plano (p, mu).
  mutacao_v2_colapso.pdf   mediana do raio da colônia contra t (acima) e contra mu*t (abaixo).
Tabelas (impressas em LaTeX): fronteiras; controle mu_C = 0; nascimento dos núcleos; densidade e
percolação; altura dos degraus (Tabela 5.20, desde 19/12/2026 impressa aqui).
Também imprime, desde 19/12/2026, as contagens da nucleação por célula (b, mu, L), em L = 101 e 201:
realizações, alcances, alcances antes de qualquer nucleação e realizações com nucleação (Seção 5.4.4).
19/12/2026: o p*_c sem mutação (coluna da Tabela 5.18, Tabela 5.20 e pontilhado da Figura 5.10) passa a
ser o de sete tamanhos da Tabela 5.1, lido de resultados_verificacao/tabelas_limiar.json (gravado por
tabelas_limiar.py); sem o arquivo, usa o de quatro tamanhos, como antes. As fronteiras com mutação, as
incertezas e as figuras não mudam: os sorteios do bootstrap seguem a mesma ordem.
"""
import json, os, collections
import numpy as np
import estilo as E

E.aplicar()
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'mutacao_v2_moore1_eps1e-05_n09')
B_VALS, MUS = [1.07, 1.45, 1.55], [1e-3, 3e-3, 1e-2, 3e-2]
PC_MU0_QUATRO = {1.07: 0.3559, 1.45: 0.2076, 1.55: 0.1309}   # Tabela 5.1 até 18/12/2026: quatro tamanhos


def _pc_mu0():
    """p*_c sem mutação: o de sete tamanhos da Tabela 5.1, se tabelas_limiar.py já gravou o JSON."""
    arq = os.path.join(AQUI, 'resultados_verificacao', 'tabelas_limiar.json')
    if not os.path.exists(arq):
        print('% aviso: falta resultados_verificacao/tabelas_limiar.json (rode tabelas_limiar.py); '
              'p*_c de quatro tamanhos')
        return dict(PC_MU0_QUATRO)
    J = json.load(open(arq, encoding='utf-8'))['b']
    return {b: J[f'{b:g}']['ponto'] for b in B_VALS}


PC_MU0 = _pc_mu0()
GRADE = {float(k): v for k, v in json.load(open(os.path.join(PASTA, 'grade_fina.json'))).items()}
ROT_MU = {1e-3: r'$10^{-3}$', 3e-3: r'$3\times10^{-3}$', 1e-2: r'$10^{-2}$', 3e-2: r'$3\times10^{-2}$'}


def ler(etapa):
    idx = collections.defaultdict(list)
    for l in open(os.path.join(PASTA, etapa + '.jsonl'), encoding='utf-8'):
        if l.strip():
            r = json.loads(l)
            idx[(r['b'], r['L'], r['mu'], round(r['p'], 2))].append(r)
    for k in idx:
        idx[k].sort(key=lambda r: r['s'])
    return idx


F, C = ler('fina'), ler('controle')
rng = np.random.default_rng(3)


def alcanca(r):
    return r['t_alc'] > 0


def antes_nuc(r):
    return r['t_alc'] > 0 and (r['t_nuc'] < 0 or r['t_alc'] < r['t_nuc'])


def fronteira(ps, P):
    for i in range(len(ps) - 1):
        if P[i] >= 0.5 > P[i + 1]:
            return ps[i] + (P[i] - 0.5) / (P[i] - P[i + 1]) * (ps[i + 1] - ps[i])
    return None


def fr_boot(I, b, L, mu, n=400):
    ps = GRADE[b]
    A = [np.array([alcanca(r) for r in I[(b, L, mu, p)]]) for p in ps]
    f0 = fronteira(ps, [a.mean() for a in A])
    if f0 is None:
        return None, None
    N = len(A[0]); bs = []
    for _ in range(n):
        ix = rng.integers(0, N, N)                  # as mesmas sementes em todo p
        f = fronteira(ps, [a[ix].mean() for a in A])
        if f is not None:
            bs.append(f)
    return f0, float(np.std(bs))


def v(x, c=3):
    return f'${x:.{c}f}$'.replace('.', '{,}')


# ------------------------------------------------------------------ tabelas
print('% ---- Tabela: fronteiras (P_alc = 1/2), bootstrap sobre sementes')
for b in B_VALS:
    cel = []
    for mu in MUS:
        for L in (101, 201):
            f, e = fr_boot(F, b, L, mu)
            cel.append('---' if f is None else f'${f:.3f} \\pm {max(e, 0.0005):.3f}$'.replace('.', '{,}'))
    print(f'        {v(b, 2)} & {v(PC_MU0[b])} & ' + ' & '.join(cel) + r' \\')
print('% ---- Tabela: controle mu_C = 0, b = 1,07, L = 101')
lin1, lin2 = [], []
for mu in MUS:
    f, e = fr_boot(F, 1.07, 101, mu); fc, ec = fr_boot(C, 1.07, 101, mu)
    lin1.append(f'${f:.3f}$'.replace('.', '{,}')); lin2.append(f'${fc:.3f}$'.replace('.', '{,}'))
print('        simétrico & ' + ' & '.join(lin1) + r' \\')
print('        $\\taxamut_{\\estC}=0$ & ' + ' & '.join(lin2) + r' \\')
print('% ---- Tabela: nascimento dos núcleos (todas as células da fina)')
for b in B_VALS:
    for mu in MUS:
        x = [r['nuc'] for k, rs in F.items() if k[0] == b and k[2] == mu for r in rs if r['nuc']]
        if len(x) < 20:
            continue
        n = collections.Counter(min(y['n_nasc'], 5) for y in x)
        tot = len(x)
        print(f'        {v(b, 2)} & {ROT_MU[mu]} & ${tot}$ & ' +
              ' & '.join(f'${100 * n.get(k, 0) / tot:.0f}\\%$' for k in (1, 2, 3, 4)) +
              f' & ${100 * n.get(5, 0) / tot:.0f}\\%$ \\\\')
print('% ---- Tabela: densidade e percolação nos 20% finais (L = 101)')
for b, p in ((1.07, 0.42), (1.45, 0.36), (1.55, 0.16)):
    for mu in MUS:
        rs = F[(b, 101, mu, p)]
        alc = np.mean([alcanca(r) for r in rs])
        rho = np.mean([r['rho_est'] for r in rs]); ant = np.mean([r['rho_ant'] for r in rs if r['rho_ant'] is not None])
        perc = np.mean([r['perc'] for r in rs])
        est = 'sim' if abs(rho - ant) < 0.01 else 'não'
        print(f'        $({b:.2f};\\,{p:.2f})$ & {ROT_MU[mu]} & {v(alc, 2)} & {v(rho)} & {v(ant)} & {v(perc, 2)} & {est} \\\\'.replace('.', '{,}', 2) if False else
              f'        {v(b, 2)} & {v(p, 2)} & {ROT_MU[mu]} & {v(alc, 2)} & {v(rho)} & {v(perc, 2)} & {est} \\\\')


def fronteira0(I, b, L, mu):
    """A fronteira sem reamostragem (não consome sorteios do gerador)."""
    return fronteira(GRADE[b], [np.mean([alcanca(r) for r in I[(b, L, mu, p)]]) for p in GRADE[b]])


print('% ---- Tabela: altura dos degraus, diferença das fronteiras de b vizinhos: sem mutação (p*_c) e com'
      ' mutação (L = 101)')
for b1, b2, rot in ((1.07, 1.45, r'$4/3$ ($\Tent=1{,}07\to1{,}45$)'), (1.45, 1.55, r'$3/2$ ($\Tent=1{,}45\to1{,}55$)')):
    cel = [v(PC_MU0[b1] - PC_MU0[b2])]
    for mu in MUS:
        f1, f2 = fronteira0(F, b1, 101, mu), fronteira0(F, b2, 101, mu)
        cel.append('---' if f1 is None or f2 is None else v(f1 - f2))
    print(f'        {rot} & ' + ' & '.join(cel) + r' \\')
print('% ---- Nucleação (Seção 5.4.4): por célula, somando a grade de p; R = alcances antes de qualquer'
      ' nucleação / alcances')
for b in B_VALS:
    for mu in MUS:
        for L in (101, 201):
            rs = [r for k, x in F.items() if k[0] == b and k[1] == L and k[2] == mu for r in x]
            alc = sum(alcanca(r) for r in rs)
            ant = sum(antes_nuc(r) for r in rs)
            nuc = sum(r['t_nuc'] >= 0 for r in rs)
            R = f'{ant / alc:.3f}' if alc else '---'
            print(f'%   b = {b:.2f}, mu = {mu:.0e}, L = {L}: {len(rs)} realizações, {alc} alcances, '
                  f'{ant} antes de qualquer nucleação (R = {R}), {nuc} com nucleação')

# ------------------------------------------------------------------ figura: P_alc contra p
cores = {1e-3: E.AZUL, 3e-3: E.AZUL_PALIDO, 1e-2: E.VERMELHO_MEDIO, 3e-2: E.VERMELHO}
fig, axs = E.figura(1, 3, altura=6.0)
for ax, b in zip(axs, B_VALS):
    ps = GRADE[b]
    for mu in MUS:
        for L, ls in ((101, '-'), (201, '--')):
            P = [np.mean([alcanca(r) for r in F[(b, L, mu, p)]]) for p in ps]
            ax.plot(ps, P, ls=ls, marker='o' if L == 101 else None, ms=2.2, lw=0.9, color=cores[mu],
                    label=ROT_MU[mu] if L == 101 else None)
    ax.axvline(PC_MU0[b], color=E.PRETO, ls=':', lw=0.8)
    ax.axhline(0.5, color=E.CINZA, lw=0.5)
    ax.set_title(rf'$b={E.num(b, 2)}$'); ax.set_xlabel(r'Fração de buracos $p$')
    ax.set_ylim(-0.03, 1.03); ax.grid(ls=':'); E.virgula(ax)
axs[0].set_ylabel(r'$P_{\mathrm{alc}}$')
axs[0].legend(title=r'$\mu$', fontsize=E.TAM_ANOTACAO, title_fontsize=E.TAM_ANOTACAO, loc='lower left')
E.salvar(fig, 'mutacao_v2_alcance')

# ------------------------------------------------------------------ figura: alcance antes da nucleação
fig, axs = E.figura(1, 3, altura=5.6)
for ax, b in zip(axs, B_VALS):
    ps = GRADE[b]
    M = np.array([[np.mean([antes_nuc(r) for r in F[(b, 101, mu, p)]]) for p in ps] for mu in MUS])
    dp = ps[1] - ps[0]
    im = ax.pcolormesh(np.append(np.array(ps) - dp / 2, ps[-1] + dp / 2), np.arange(len(MUS) + 1), M,
                       cmap='viridis', vmin=0, vmax=1, shading='flat')
    ax.set_yticks(np.arange(len(MUS)) + 0.5); ax.set_yticklabels([ROT_MU[m] for m in MUS] if b == B_VALS[0] else [])
    ax.set_title(rf'$b={E.num(b, 2)}$'); ax.set_xlabel(r'Fração de buracos $p$'); E.virgula(ax, eixos='x')
axs[0].set_ylabel(r'Taxa de mutação $\mu$')
cb = fig.colorbar(im, ax=list(axs), fraction=0.03, pad=0.02)
cb.set_label('alcance antes da nucleação'); E.virgula(cb.ax, eixos='y')
E.salvar(fig, 'mutacao_v2_diagrama')

# ------------------------------------------------------------------ figura: o teste de colapso em mu t
fig, axs = E.figura(2, 3, altura=10.0)
for j, (b, p) in enumerate(((1.07, 0.44), (1.45, 0.38), (1.55, 0.18))):
    for mu in MUS:
        rs = F[(b, 101, mu, p)]
        ts = sorted({t for r in rs for t, _ in r['raio_serie']})
        M = []
        for r in rs:
            d = dict((t, x) for t, x in r['raio_serie'])
            ult, linha = 0.0, []
            for t in ts:                              # depois do fim da trajetória, vale o último valor
                ult = d.get(t, ult if t > r['t_fim'] else ult); linha.append(d.get(t, ult))
            M.append(linha)
        med = np.median(np.array(M), axis=0)
        axs[0, j].plot(ts, med, color=cores[mu], lw=1.0, label=ROT_MU[mu])
        axs[1, j].plot(mu * np.array(ts), med, color=cores[mu], lw=1.0)
    axs[0, j].set_title(rf'$b={E.num(b, 2)}$, $p={E.num(p, 2)}$')
    for i, ax in enumerate(axs[:, j]):
        ax.set_xscale('log'); ax.grid(ls=':'); ax.axhline(1, color=E.CINZA, lw=0.6)
        ax.set_xlabel(r'Tempo $t$' if i == 0 else r'$\mu t$'); E.virgula(ax, eixos='y')
for ax in axs[:, 0]:
    ax.set_ylabel(r'raio mediano / $(L/2-1)$')
axs[0, 0].legend(title=r'$\mu$', fontsize=E.TAM_ANOTACAO, title_fontsize=E.TAM_ANOTACAO, loc='lower right')
E.salvar(fig, 'mutacao_v2_colapso')
