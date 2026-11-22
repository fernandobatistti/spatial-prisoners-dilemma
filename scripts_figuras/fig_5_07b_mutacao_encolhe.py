"""
Seção 5.5: uma mutação D -> C que deixa a colônia MENOR, refeita a partir de uma realização real
do evento raro (final_55.py, parte A).

    python fig_5_07b_mutacao_encolhe.py     # ~1 min

Refaz a realização (b = 1,07, p = 0,42, L = 101, semente 2060) com as funções de evento_raro.py,
aplicando as mesmas mutações até a de número 39, confere que ela destrava e que a colônia perde
cinco sítios (o registrado), e desenha, numa janela 9 x 9 em torno do mutante: o estado ancorado
antes, o mutante, e cada passo até a frente reancorar, com o ganho de cada sítio.
"""
import os, sys
import numpy as np
import matplotlib.patches as patches
import estilo as E

E.aplicar()
import matplotlib.pyplot as plt
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import evento_raro as ER   # noqa: E402

motor = ER.motor
C, D = motor.INDICE_C, motor.INDICE_D
b, p, L, s, K = 1.07, 0.42, 101, 60, 38          # K: índice (a partir de 0) da mutação mostrada
dirs = motor.gerar_vizinhanca('moore', 1)
ER.configurar_motor(b)
semente = ER.SEMENTE_BASE + s
np.random.seed(semente)
grid, _, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
ativo, ell, ux, uy = motor.construir_substrato(grid, colonia, origem, L, dirs)
comp = ell >= 0
alvo = L // 2 - 1
raio = np.maximum(np.abs(ux), np.abs(uy)).astype(np.float64)
PM = motor.matriz_payoff()
di, du = np.zeros((1, 1), np.int32), np.zeros((1, 1))
rng = np.random.default_rng(ER.SEMENTE_MUTANTE + semente)
grid, est = ER.relaxar(grid, ativo, comp, raio, alvo, L, PM, dirs, di, du, ER.T_ANCORA)
for k in range(K + 1):
    cand = ER.candidatos(grid, ativo, comp, dirs)
    r, c = cand[rng.integers(len(cand))]
    antes, g_antes = est, grid.copy()
    grid = grid.copy(); grid[r, c] = C
    g_mut = grid.copy()
    grid, est = ER.relaxar(grid, ativo, comp, raio, alvo, L, PM, dirs, di, du, ER.T_RELAX)
dN = est['n_medio'] - antes['n_medio']
print(f'  mutação {K + 1} em ({r}, {c}): destravou = {est["canon"] != antes["canon"]}, tau_a = {est["tau"]}, '
      f'massa da colônia {antes["n_medio"]:.0f} -> {est["n_medio"]:.0f} (Delta = {dN:+.0f}); registrado: -5')
assert est['canon'] != antes['canon'] and round(dN) == -5
quadros = [g_antes, g_mut]
g = g_mut.copy()
for _ in range(int(est['tau'])):
    g = ER._passo(g, ativo, L, PM, dirs, di, du); quadros.append(g.copy())


def ncoop(g):
    e = ((g == C) & ativo).astype(np.int16)
    return sum(np.roll(np.roll(e, int(d[0]), 0), int(d[1]), 1) for d in dirs)


def janela(ax, g, centro, n, titulo):
    nc = ncoop(g)
    r0, c0 = centro[0] - n // 2, centro[1] - n // 2
    for a in range(n):
        for bb in range(n):
            rr, cc = (r0 + a) % L, (c0 + bb) % L
            cor = E.PRETO if not ativo[rr, cc] else (E.COOPERADOR if g[rr, cc] == C else E.DESERTOR)
            ax.add_patch(patches.Rectangle((bb, a), 1, 1, facecolor=cor, edgecolor='white', lw=0.8))
            if ativo[rr, cc]:
                kk = int(nc[rr, cc])
                txt = f'{kk}' if g[rr, cc] == C else ('0' if kk == 0 else ('b' if kk == 1 else f'{kk}b'))
                ax.text(bb + 0.5, a + 0.53, f'${txt}$', ha='center', va='center', color='white', fontsize=5.6)
    a, bb = n // 2, n // 2
    ax.add_patch(patches.Rectangle((bb + 0.06, a + 0.06), 0.88, 0.88, fill=False, edgecolor='yellow', lw=1.6, zorder=6))
    ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(titulo, fontsize=E.TAM_NUMERO, pad=3)


tit = ['(a) ancorada', '(b) a mutação'] + [f'({"cdefgh"[i]}) passo {i + 1}' for i in range(len(quadros) - 2)]
fig, axs = E.figura(1, len(quadros), altura=4.6)
for ax, q, t in zip(axs, quadros, tit):
    janela(ax, q, (int(r), int(c)), 9, t)
E.salvar(fig, 'raro_v2_encolhe')
