"""
Seção 5.4: o nascimento real de um núcleo, refeito a partir de uma realização de mutacao_v2.py.

    python fig_5_06b_nucleo.py        # ~1 min

Refaz a realização (mesmo substrato, mesmo gerador de mutações, mesmas regras de
mutacao_v2.uma_rodada) até a nucleação registrada, confere o passo de nascimento, o tamanho ao
nascer e o passo da nucleação gravados, e desenha: em cima, uma janela 9 x 9 em torno do núcleo,
do passo anterior ao nascimento até a nucleação, com o ganho de cada sítio (k para cooperador,
m b para desertor); embaixo, a rede inteira no nascimento e na nucleação.
"""
import json, os, sys
import numpy as np
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import estilo as E

E.aplicar()
import matplotlib.pyplot as plt
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import mutacao_v2 as MV   # noqa: E402

motor = MV.motor
C, D = motor.INDICE_C, motor.INDICE_D
b, p, mu, s, L = 1.07, 0.54, 1e-3, 169, 101
reg = None
for l in open(os.path.join(AQUI, 'mutacao_v2_moore1_eps1e-05_n09', 'fina.jsonl'), encoding='utf-8'):
    r = json.loads(l)
    if r['b'] == b and r['L'] == L and r['mu'] == mu and round(r['p'], 2) == p and r['s'] == s:
        reg = r; break
nuc = reg['nuc']
t0, t1 = nuc['t_nasc'], reg['t_nuc']

# ---- a mesma trajetória de mutacao_v2.uma_rodada, guardando os estados de t0 - 1 até t1
dirs = motor.gerar_vizinhanca('moore', 1)
MV.VM.configurar_motor(b, mu)
labels = np.zeros((L, L), np.int32); qr = np.zeros(L * L, np.int32); qc = np.zeros(L * L, np.int32)
ox = np.zeros((L, L), np.int32); oy = np.zeros((L, L), np.int32)
px = np.zeros(L * L + 1, np.bool_); py = np.zeros(L * L + 1, np.bool_); keep = np.zeros(L * L + 1, np.bool_)
semente = MV.SEMENTE_BASE + s
np.random.seed(semente)
grid, _, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
ativo, ell, ux, uy = motor.construir_substrato(grid, colonia, origem, L, dirs)
rng = np.random.default_rng(MV.SEMENTE_MUTACAO + semente)
PM = motor.matriz_payoff()
di, du = np.zeros((1, 1), np.int32), np.zeros((1, 1))
estados = {}
for t in range(1, t1 + 1):
    _, _, pay = motor.censo_e_payoff_numba(grid, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], dirs)
    prop = motor.escolha_racional_numba(grid, pay, L, 0.0, 0.0, dirs, di, du)
    rr = rng.random((L, L))
    mut = ((grid == C) & (rr < mu)) | ((grid == D) & (rr < mu))
    grid = np.where(mut, (prop + 1) % motor.NUM_STRATEGIES, prop).astype(np.int32)
    grid[~ativo] = motor.INDICE_BURACO
    eh_c = grid == C
    nlab = motor.rotular_toro(eh_c, L, dirs, labels, qr, qc, ox, oy, px, py)
    colonia = motor.atualizar_colonia(labels, nlab, colonia, L, dirs, keep)
    if t >= t0 - 1:
        estados[t] = (grid.copy(), colonia.copy(), labels.copy())


def ncoop(g):
    e = ((g == C) & ativo).astype(np.int16)
    return sum(np.roll(np.roll(e, int(d[0]), 0), int(d[1]), 1) for d in dirs)


g0, col0, lab0 = estados[t0]
fora = (g0 == C) & ~col0
k = lab0[nuc['r'], nuc['c']]
tam_nasc = int(((lab0 == k) & fora).sum())
g1, col1, lab1 = estados[t1]
fora1 = (g1 == C) & ~col1
tam1 = np.bincount(lab1[fora1].ravel()).max() if fora1.any() else 0
print(f'  registro: nascimento em t = {t0} com {nuc["n_nasc"]} sítios em ({nuc["r"]}, {nuc["c"]}); nucleação em t = {t1}')
print(f'  refeito : no passo {t0} o aglomerado fora da colônia em ({nuc["r"]}, {nuc["c"]}) tem {tam_nasc} sítios; '
      f'em t = {t1} o maior fora da colônia tem {tam1}  ->  {"confere" if tam_nasc == nuc["n_nasc"] and tam1 >= 9 else "NÃO CONFERE"}')
assert tam_nasc == nuc['n_nasc'] and tam1 >= 9


def janela(ax, g, centro, n, titulo, molduras=()):
    nc = ncoop(g)
    r0, c0 = centro[0] - n // 2, centro[1] - n // 2
    for a in range(n):
        for bb in range(n):
            r, c = (r0 + a) % L, (c0 + bb) % L
            cor = E.PRETO if not ativo[r, c] else (E.COOPERADOR if g[r, c] == C else E.DESERTOR)
            ax.add_patch(patches.Rectangle((bb, a), 1, 1, facecolor=cor, edgecolor='white', lw=0.8))
            if ativo[r, c]:
                kk = int(nc[r, c])
                txt = f'{kk}' if g[r, c] == C else ('0' if kk == 0 else ('b' if kk == 1 else f'{kk}b'))
                ax.text(bb + 0.5, a + 0.53, f'${txt}$', ha='center', va='center', color='white', fontsize=6.2)
    for (rr, cc) in molduras:
        a, bb = (rr - r0) % L, (cc - c0) % L
        ax.add_patch(patches.Rectangle((bb + 0.06, a + 0.06), 0.88, 0.88, fill=False, edgecolor='yellow', lw=1.6, zorder=6))
    ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(titulo, fontsize=E.TAM_NUMERO, pad=3)


def rede(ax, g, col, titulo, caixa):
    img = np.where(~ativo, 0, np.where(g == C, np.where(col, 1, 2), 3))
    ax.imshow(img, cmap=ListedColormap([E.PRETO, E.COOPERADOR, 'yellow', E.DESERTOR]), vmin=0, vmax=3,
              interpolation='nearest')
    (r0, c0), n = caixa
    ax.add_patch(patches.Rectangle((c0 - 0.5, r0 - 0.5), n, n, fill=False, edgecolor='white', lw=1.0))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(titulo, fontsize=E.TAM_NUMERO, pad=3)


nasc = [tuple(map(int, x)) for x in np.argwhere((lab0 == k) & fora)]
centro = (nuc['r'], nuc['c'])                       # um sítio do núcleo (a média falharia no contorno periódico)
n = 9
tempos = [t0 - 1, t0] + [t for t in range(t0 + 1, t1 + 1)][:2]
fig = plt.figure(figsize=(E.LARGURA, 11.5 * E.CM))
gs = fig.add_gridspec(2, 2 * len(tempos), height_ratios=[1, 1.55])
letras = 'abcdefgh'
for i, t in enumerate(tempos):
    ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
    janela(ax, estados[t][0], centro, n, rf'({letras[i]}) $t={t}$', molduras=nasc)
caixa = ((centro[0] - n // 2, centro[1] - n // 2), n)
ax = fig.add_subplot(gs[1, 0:len(tempos)]); rede(ax, g0, col0, rf'({letras[len(tempos)]}) a rede em $t={t0}$', caixa)
ax = fig.add_subplot(gs[1, len(tempos):]); rede(ax, g1, col1, rf'({letras[len(tempos) + 1]}) a rede em $t={t1}$', caixa)
E.salvar(fig, 'mutacao_v2_nucleo')
