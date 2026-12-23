"""
Figura 3.1 — Substratos aninhados (substrato_aninhado.pdf).

O mesmo sorteio de buracos em duas frações, p = 0,40 e 0,41, numa rede com L = 31 e a semente 2000, com
o bloco 9 x 9 da colônia inicial no centro. O sorteio é o do motor (engine_v2.inicializar_universo): com a
semente fixa, numpy.random.choice sem reposição toma os primeiros N_h = round(p L^2) sítios de uma mesma
permutação dos L^2 sítios, e por isso os buracos de um p menor estão contidos nos de um maior.
(a) p = 0,40, os buracos em preto; (b) p = 0,41, os mesmos buracos e, em cinza, os novos.

Imprime o número de buracos de cada painel e confere o aninhamento. Não usa Numba.

    python fig_3_aninhamento.py
    python fig_3_aninhamento.py --conferir   # compara com o sorteio do próprio motor (precisa do Numba)
"""
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

import estilo as E

E.aplicar()

L, SEMENTE, PS, LADO = 31, 2000, (0.40, 0.41), 9


def buracos(p):
    """Os buracos do motor: np.random.seed(semente) e numpy.random.choice sem reposição."""
    np.random.seed(SEMENTE)
    n = L * L
    idx = np.random.choice(n, int(round(n * p)), replace=False)
    h = np.zeros(n, bool)
    h[idx] = True
    return h.reshape(L, L)


def bloco():
    """O bloco LADO x LADO da colônia inicial, centrado (L ímpar)."""
    m = np.zeros((L, L), bool)
    r0 = (L - LADO) // 2
    m[r0:r0 + LADO, r0:r0 + LADO] = True
    return m, r0


def conferir(H):
    import engine_v2 as motor
    motor.CONFIG_BURACOS = []
    motor.CONFIG_INVASORES = [{"tipo": "cartesiano", "x": 0, "y": 0, "tamanho": LADO}]
    blk, _ = bloco()
    ok = True
    for p, h in zip(PS, H):
        np.random.seed(SEMENTE)
        grid, _, colonia, _ = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
        ok &= np.array_equal(grid == motor.INDICE_BURACO, h)
        ok &= np.array_equal(colonia, blk & ~h)
    print('  [conferir] sorteio e colônia iguais aos do motor: ' + ('SIM' if ok else 'NÃO'))


def main():
    H = [buracos(p) for p in PS]
    assert not (H[0] & ~H[1]).any(), 'os buracos de p menor não estão contidos nos de p maior'
    novos = H[1] & ~H[0]
    print(f'  p = {PS[0]}: {int(H[0].sum())} buracos; p = {PS[1]}: {int(H[1].sum())} '
          f'(os mesmos e mais {int(novos.sum())}); aninhados: SIM')
    if '--conferir' in sys.argv:
        conferir(H)
    _, r0 = bloco()
    cm = ListedColormap(['#ffffff', E.BURACO, E.CINZA])
    fig, axs = E.figura(1, 2, altura=6.2, largura=0.72)
    for k, ax in enumerate(axs):
        img = H[0].astype(int) + (2 * novos.astype(int) if k == 1 else 0)
        ax.imshow(img, cmap=cm, vmin=0, vmax=2, interpolation='nearest')
        ax.set_xticks(np.arange(-0.5, L, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, L, 1), minor=True)
        ax.grid(which='minor', color=E.CINZA_CLARO, linewidth=0.3)
        ax.tick_params(which='both', length=0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.add_patch(Rectangle((r0 - 0.5, r0 - 0.5), LADO, LADO, fill=False, edgecolor=E.AZUL, linewidth=1.0))
        ax.set_title(r'(%s) $p=%s$' % ('ab'[k], E.num(PS[k], 2)))
    E.salvar(fig, 'substrato_aninhado', recortar=False)


if __name__ == '__main__':
    main()
