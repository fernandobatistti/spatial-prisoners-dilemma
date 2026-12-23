"""
Figura 3.4 (Seção 3.6.2): como os três estimadores do limiar dinâmico são lidos nas curvas, em
b = 1,07, com os dados da varredura fina (L = 51, 101, 201 e 401, 400 realizações por ponto, teto
de 3000 passos).

    python fig_3_estimadores.py      # segundos; lê os dados do experimento do limiar

  (a) o território médio contra p, uma curva por tamanho, com os cruzamentos entre tamanhos
      consecutivos (a estimativa inferior);
  (b) a mesma figura perto dos cruzamentos;
  (c) P_alc contra p, com a meia altura p_1/2(L) de cada tamanho (a estimativa superior sai da sua
      extrapolação) e a cota sem ajuste p_0(L): o menor p da grade a partir do qual nenhuma das
      realizações alcança a borda, nele e em todos os valores acima, com as indecisas contadas como
      não alcance, a convenção das estimativas.

Os painéis (a) e (b) são os da antiga Figura A.8 (fig_A_territorio_cruzamento.py). Usa as funções de
fig_5_01_03_limiar_dinamico.py (carregar, cruzamento, meia_altura), as mesmas das Figuras 5.1 e 5.2,
na grade comum aos quatro tamanhos. Imprime os valores desenhados, para conferir com o texto: em
b = 1,07, os cruzamentos valem 0,321, 0,345 e 0,350 e as meias alturas, 0,420, 0,388, 0,374 e 0,367.
"""
import os

import numpy as np

import estilo as E

E.aplicar()
AQUI = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(AQUI, 'fig_5_01_03_limiar_dinamico.py'), encoding='utf-8').read()
A = {'__file__': os.path.join(AQUI, 'fig_5_01_03_limiar_dinamico.py'), '__name__': 'A'}
exec(compile(src.split('if __name__ == "__main__":')[0], 'fig_5_01_03', 'exec'), A)

B = 1.07
JANELA_ZOOM = ((0.305, 0.362), (0.23, 0.62))     # a da antiga Figura A.8(b)


def cota(ps, P):
    """Menor p da grade a partir do qual P = 0 nele e em todos os valores acima (None se não há)."""
    p0 = None
    for p, v in zip(reversed(ps), reversed(P)):
        if v > 0:
            break
        p0 = p
    return p0


d = A['carregar'](A['PASTA'])[B]
ps, Ls = np.array(d['ps']), d['Ls']
T = {L: np.array([np.mean(d['frac'][(L, p)]) for p in ps]) for L in Ls}
P = {L: np.array([np.mean(d['alc'][(L, p)] == 1) for p in ps]) for L in Ls}
n_real = {L: min(len(d['alc'][(L, p)]) for p in ps) for L in Ls}
cores, marcas = E.cores_tamanhos(Ls), E.marcas_tamanhos(Ls)

print(f'b = {B}: grade comum de p, {ps[0]:.4f} a {ps[-1]:.4f}, {len(ps)} pontos; '
      f'realizações por ponto: {", ".join(f"{L}: {n_real[L]}" for L in Ls)}')
cruz = []
for L1, L2 in zip(Ls[:-1], Ls[1:]):
    c = A['cruzamento'](list(ps), list(T[L1]), list(T[L2]))
    if c is None:
        print(f'  cruzamento ({L1}, {L2}): as curvas não se cruzam na janela')
        continue
    yc = float(np.interp(c, ps, T[L2]))
    cruz.append((L1, L2, c, yc))
    print(f'  cruzamento ({L1}, {L2}): p = {c:.4f}, território {yc:.3f}')
meia, p0 = {}, {}
for L in Ls:
    meia[L] = A['meia_altura'](list(ps), list(P[L]))
    p0[L] = cota(list(ps), list(P[L]))
    # a cota na grade inteira de L, que pode ter pontos fora da grade comum
    todos = sorted({p for (LL, p) in d['alc'] if LL == L})
    p0_todos = cota(todos, [np.mean(d['alc'][(L, p)] == 1) for p in todos])
    nota = '' if p0_todos == p0[L] else f' (na grade inteira de L: {p0_todos})'
    s_meia = 'não cruza 1/2' if meia[L] is None else f'{meia[L]:.4f}'
    s_p0 = 'P_alc > 0 até o fim da janela' if p0[L] is None else f'{p0[L]:.4f}'
    print(f'  L = {L}: meia altura {s_meia}; cota p_0 {s_p0}{nota}')

fig, axs = E.figura(1, 3, altura=6.2)
for k, ax in enumerate(axs[:2]):
    for L in Ls:
        ax.plot(ps, T[L], marker=marcas[L], color=cores[L], ms=2.6, lw=0.9, label=rf'$L={L}$')
    for L1, L2, c, yc in cruz:
        ax.plot([c], [yc], 'o', mfc='none', mec=E.PRETO, ms=6, mew=0.9, zorder=5)
    ax.set_xlabel(r'Fração de buracos $p$')
    ax.grid(ls=':')
axs[0].set_ylabel(r'Território médio $\langle\mathcal{T}\rangle$')
axs[0].set_title(r'(a) território')
(x0, x1), (y0, y1) = JANELA_ZOOM
if cruz and not all(x0 < c < x1 and y0 < yc < y1 for _, _, c, yc in cruz):   # outros dados: janela pelos cruzamentos
    cs, ys = [c for *_, c, _ in cruz], [yc for *_, yc in cruz]
    x0, x1 = min(cs) - 0.02, max(cs) + 0.015
    y0, y1 = max(0.0, min(ys) - 0.15), min(1.0, max(ys) + 0.15)
axs[1].set_xlim(x0, x1)
axs[1].set_ylim(y0, y1)
axs[1].set_title(r'(b) perto dos cruzamentos')
axs[0].legend(fontsize=E.TAM_ANOTACAO, loc='upper right')

ax = axs[2]
ax.axhline(0.5, color=E.CINZA, ls='--', lw=0.7, zorder=1)
Y_P0 = {L: -0.05 - 0.035 * i for i, L in enumerate(Ls)}   # uma linha por tamanho, abaixo de P_alc = 0
for L in Ls:
    ax.plot(ps, P[L], marker=marcas[L], color=cores[L], ms=2.6, lw=0.9, zorder=3)
    if meia[L] is not None:
        ax.plot([meia[L]], [0.5], marker=marcas[L], mfc='white', mec=cores[L], ms=6, mew=1.0, zorder=5)
    if p0[L] is not None:
        ax.plot([p0[L]], [Y_P0[L]], marker='^', mfc='none', mec=cores[L], ms=4.5, mew=1.0, zorder=5)
xs_meia = [v for v in meia.values() if v is not None]
xs_p0 = [v for v in p0.values() if v is not None]
if xs_meia:
    ax.annotate(r'$p_{1/2}(L)$', xy=(min(xs_meia), 0.5), xytext=(ps[0] + 0.004, 0.27),
                fontsize=E.TAM_ANOTACAO, ha='left', va='center',
                arrowprops=dict(arrowstyle='-', color=E.CINZA_ESCURO, lw=0.5, shrinkA=1, shrinkB=4))
if xs_p0:
    ax.text(min(xs_p0) - 0.008, float(np.mean(list(Y_P0.values()))), r'$p_0(L)$',
            fontsize=E.TAM_ANOTACAO, ha='right', va='center')
ax.set_ylim(-0.21, 1.04)
ax.set_xlim(ps[0] - 0.01, ps[-1] + 0.01)
ax.set_yticks([0, 0.5, 1])
ax.set_xlabel(r'Fração de buracos $p$')
ax.set_ylabel(r'$P_{\mathrm{alc}}$')
ax.set_title(r'(c) probabilidade de alcance')
ax.grid(ls=':')
E.virgula(*axs)
E.salvar(fig, 'estimadores_limiar')
