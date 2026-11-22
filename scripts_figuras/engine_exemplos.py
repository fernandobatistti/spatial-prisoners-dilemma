"""
engine_exemplos.py — estruturas coerentes do modelo de Nowak e May (Seção 2.2.5) e a
condição inicial aleatória da validação (Seção 4.2).

Gera duas coisas:

  1. QUADROS: um PDF vetorial por instante, numa pasta por estrutura, para examinar a
     evolução passo a passo:

        exemplos/desertor_unico/b_1.10/t_000.pdf ...
        exemplos/desertor_unico/b_1.30/...
        exemplos/desertor_unico/b_1.50/...
        exemplos/caleidoscopio/t_000.pdf ... t_128.pdf
        exemplos/invasao/t_000.pdf ... t_170.pdf          (b = 1,70)
        exemplos/cruz_diagonal/t_000.pdf ... t_170.pdf    (b = 1,90)
        exemplos/caminhante/t_000.pdf ...
        exemplos/big_bang/t_000.pdf ... t_030.pdf
        exemplos/aleatoria/coexistencia_semente_8315265/...
        exemplos/aleatoria/extincao_semente_3188260/...
        exemplos/aleatoria/caminhante_semente_7415800/...

  2. PAINÉIS da dissertação, gravados em ../figuras pelo estilo.py:

        estrutura_desertor_unico.pdf   estrutura_caleidoscopio.pdf
        estrutura_invasao_cruz.pdf
        estrutura_caminhante.pdf       estrutura_big_bang.pdf
        validacao_aleatoria.pdf        (Capítulo 4)

Uso:
    python engine_exemplos.py                       # tudo (quadros e painéis)
    python engine_exemplos.py big_bang caminhante   # só essas estruturas
    python engine_exemplos.py --sem-quadros         # só os painéis (é o que gerar_figuras faz)
    python engine_exemplos.py --sem-paineis --png   # só os quadros, em PNG em vez de PDF
    python engine_exemplos.py --saida OUTRA_PASTA   # quadros em outra pasta

Modelo: o mesmo do motor (engine_v2.py) com a regra de imitar o melhor, atualização
síncrona, vizinhança de Moore, sem autointeração, toro, R=1, S=0, T=b, P=epsilon=1e-4.
A dinâmica vem de nucleo_numpy.py, verificado bit a bit contra o motor. Convenção dos
estados: 0 = cooperador, 1 = desertor, 2 = buraco.

Cada estrutura é CONFERIDA antes de desenhar (assert): as sequências do desertor único
(Apêndice B), a conservação e o passo do caminhante, os números de cooperadores do big bang
(os mesmos dos quadros originais do autor, L=51), a simetria do caleidoscópio e a fração
estacionária das três sementes da validação (as mesmas de dados/resumo_validacao.csv).
"""
import argparse
import os

import numpy as np
import matplotlib.patches as patches
from matplotlib.path import Path

import estilo as E
from nucleo_numpy import passo_racional

EPS = 1e-4
C, D, H = 0, 1, 2


def passo(g, b):
    return passo_racional(g, 1.0, 0.0, b, EPS)[0]


def evoluir(g, b, T):
    """Lista com os estados t = 0, 1, ..., T."""
    seq = [g.copy()]
    for _ in range(T):
        g = passo(g, b)
        seq.append(g)
    return seq


def n_coop(g):
    return int((g == C).sum())


# ==============================================================================
# DESENHO VETORIAL
# ==============================================================================
def _caminho_de_corridas(m):
    """Path composto com um retângulo por corrida horizontal de True em m (linha a linha).
    Um único Path por cor evita as 'costuras' claras entre células vizinhas no PDF."""
    verts, codes = [], []
    for r in range(m.shape[0]):
        lin = np.concatenate(([False], m[r], [False]))
        d = np.diff(lin.astype(np.int8))
        ini, fim = np.where(d == 1)[0], np.where(d == -1)[0]
        for a, b in zip(ini, fim):
            verts += [(a, r), (b, r), (b, r + 1), (a, r + 1), (a, r)]
            codes += [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
    return Path(verts, codes) if verts else None


def desenhar(ax, g, janela=None, grade=False, destacar=False, titulo=None):
    """Desenha o estado g (ou o recorte janela=(r0, r1, c0, c1)) no eixo ax.

    grade     linhas brancas finas entre as células (redes pequenas);
    destacar  circula os cooperadores quando são poucos (para vê-los numa rede grande).
    """
    if janela is not None:
        r0, r1, c0, c1 = janela
        g = g[r0:r1, c0:c1]
    nl, nc = g.shape
    ax.add_patch(patches.Rectangle((0, 0), nc, nl, facecolor=E.DESERTOR, lw=0, zorder=1))
    for estado, cor in ((C, E.COOPERADOR), (H, E.BURACO)):
        p = _caminho_de_corridas(g == estado)
        if p is not None:
            ax.add_patch(patches.PathPatch(p, facecolor=cor, lw=0, zorder=2))
    if grade:
        lw = 0.35 if max(nl, nc) <= 20 else 0.15
        for x in range(1, nc):
            ax.plot([x, x], [0, nl], color='white', lw=lw, zorder=3)
        for y in range(1, nl):
            ax.plot([0, nc], [y, y], color='white', lw=lw, zorder=3)
    if destacar and 0 < n_coop(g) <= 30:
        from scipy.ndimage import label, center_of_mass
        lab, n = label(g == C, structure=np.ones((3, 3)))
        raio = max(nl, nc) * 0.06
        moldura = patches.Rectangle((0, 0), nc, nl, transform=ax.transData)
        # a rede é um toro: um círculo que passa da borda é cortado nela e continua do outro
        # lado, como a própria rede (num recorte, janela, só é cortado)
        desloc = [(0, 0)] if janela is not None else [(dx, dy) for dx in (-nc, 0, nc) for dy in (-nl, 0, nl)]
        for (y, x) in center_of_mass(np.ones_like(lab), lab, range(1, n + 1)):
            for dx, dy in desloc:
                cx, cy = x + 0.5 + dx, y + 0.5 + dy
                if -raio < cx < nc + raio and -raio < cy < nl + raio:
                    c = patches.Circle((cx, cy), radius=raio, fill=False, edgecolor=E.PRETO,
                                       lw=0.6, zorder=4)
                    ax.add_patch(c)
                    c.set_clip_path(moldura)
    ax.add_patch(patches.Rectangle((0, 0), nc, nl, fill=False, edgecolor=E.PRETO, lw=0.5,
                                   zorder=5))
    ax.set_xlim(-0.01 * nc, 1.01 * nc)
    ax.set_ylim(1.01 * nl, -0.01 * nl)
    ax.set_aspect('equal')
    ax.axis('off')
    if titulo:
        ax.set_title(titulo, fontsize=E.TAM_NUMERO, pad=2)


def gravar_quadros(seq, pasta, b, janela=None, grade=False, destacar=False, png=False,
                   tempos=None):
    os.makedirs(pasta, exist_ok=True)
    import matplotlib.pyplot as plt
    tempos = range(len(seq)) if tempos is None else tempos
    for t in tempos:
        fig, ax = plt.subplots(figsize=(4, 4.3))
        desenhar(ax, seq[t], janela, grade, destacar,
                 titulo=rf'$t={t}$ \quad $b={E.num(b)}$ \quad $N_{{\mathsf{{C}}}}={n_coop(seq[t])}$')
        ext = 'png' if png else 'pdf'
        fig.savefig(os.path.join(pasta, f't_{t:03d}.{ext}'), dpi=200 if png else None)
        plt.close(fig)
    print(f'  {len(list(tempos))} quadros em {os.path.relpath(pasta)}')


# ==============================================================================
# ESTRUTURAS
# ==============================================================================
def desertor_unico(L, b, T):
    g = np.zeros((L, L), np.int32)
    g[L // 2, L // 2] = D
    return evoluir(g, b, T)


def caminhante_livro(L, r, c):
    """Caminhante de dez cooperadores com as coordenadas da Figura 9.8 de Nowak (2006):
    bloco 2x4 e uma 'perna' de dois sítios abaixo da última coluna; anda para cima."""
    g = np.ones((L, L), np.int32)
    g[r:r + 2, c:c + 4] = C
    g[r + 2:r + 4, c + 3] = C
    return g


# Big bang: dois caminhantes em sentidos opostos, lado a lado com UMA coluna de folga.
# Estado t=0 reconstruído dos quadros originais do autor (L=51, b=1,65): a simulação a partir
# dele reproduz sítio a sítio os quadros t=5, 6, 7, 8, 9, 14, 16 e 30.
BB_L = 51
BB_A = [(17, 29), (18, 29)] + [(r, c) for r in (19, 20) for c in range(26, 30)]  # desce
BB_B = [(r, c) for r in (32, 33) for c in range(21, 25)] + [(34, 21), (35, 21)]  # sobe
BB_NC = {5: 20, 6: 20, 7: 14, 8: 24, 9: 52, 14: 186, 16: 124, 30: 398}             # conferência


def big_bang(T=30):
    g = np.ones((BB_L, BB_L), np.int32)
    for r, c in BB_A + BB_B:
        g[r, c] = C
    return evoluir(g, 1.65, T)


# Sementes da validação (Seção 4.2: L=100, metade desertores, b=1,65, 2000 passos), com o
# mesmo sorteio do motor: mar de cooperadores e 5000 desertores sorteados sem reposição.
SEMENTES = {
    'coexistencia': (8315265, 0.30467),     # rho médio nos 500 passos finais (resumo_validacao.csv)
    'extincao': (3188260, 0.0),
    'caminhante': (7415800, 0.001),
}


def aleatoria(semente, T=2000, L=100):
    np.random.seed(semente)
    g = np.zeros((L, L), np.int32)
    idx = np.random.choice(L * L, int(round(L * L * 0.5)), replace=False)
    g.flat[idx] = D
    return evoluir(g, 1.65, T)


# ==============================================================================
# CONFERÊNCIAS
# ==============================================================================
def conferir_desertor(seqs):
    esperado = {1.10: [1, 9, 1, 9], 1.30: [1, 9, 5, 1], 1.50: [1, 9, 9, 9]}
    for b, seq in seqs.items():
        nd = [int((g == D).sum()) for g in seq[:4]]
        assert nd == esperado[b], (b, nd)
    print('  desertor único: sequências 1-9-1, 1-9-5-1 e 1-9-9 conferidas')


def conferir_caminhante(seq):
    ys = [np.where(g == C)[0].mean() for g in seq]
    assert all(n_coop(g) == 10 for g in seq)
    assert np.allclose(np.diff(ys), -1.0), np.diff(ys)
    print('  caminhante: 10 cooperadores, um sítio por passo')


def conferir_big_bang(seq):
    for t, n in BB_NC.items():
        assert n_coop(seq[t]) == n, (t, n_coop(seq[t]), n)
    print('  big bang: números de cooperadores iguais aos dos quadros originais')


def conferir_big_bang_separacoes(T=40):
    """Seção 2.2.5: o desfecho do encontro depende da separação lateral entre os caminhantes.
    O caminhante B é deslocado de -4 a +4 colunas em relação à configuração do big bang, que
    tem exatamente uma coluna de desertores entre os dois (separação 1)."""
    print('  encontro de caminhantes (b=1,65), cooperadores em t=0, 20 e 40:')
    for desloc in range(-4, 5):
        g = np.ones((BB_L, BB_L), np.int32)
        for r, c in BB_A:
            g[r, c] = C
        for r, c in BB_B:
            g[r, (c - desloc) % BB_L] = C
        seq = evoluir(g, 1.65, T)
        nc = [n_coop(seq[t]) for t in (0, 20, T)]
        sep = 1 + desloc
        res = ('big bang' if nc[-1] > nc[0] else 'aniquilam-se' if nc[-1] == 0
               else 'cruzam-se intactos' if nc[-1] == nc[0] else 'outro')
        print(f'    separação {sep:>2} coluna(s): {nc[0]:>3} {nc[1]:>4} {nc[2]:>4}  -> {res}')


def conferir_caleidoscopio(seq):
    for t in (32, 64, 124, 128):
        g = seq[t]
        assert (g == g[::-1]).all() and (g == g[:, ::-1]).all() and (g == g.T).all()
        r = np.where((g == D).any(1))[0]
        assert r.min() > 0 and r.max() < g.shape[0] - 1, 'o padrão deu a volta no toro'
    print('  caleidoscópio: simetria do quadrado preservada e sem volta no toro até t=128')


def conferir_invasao_cruz(seqs):
    L = 301
    c = L // 2
    inv, cruz = seqs[1.70], seqs[1.90]
    # invasão: atrás da frente (quadrado de lado 2t+1), só desertores, enquanto ela não dá a
    # volta no toro; a frente para em t = 162, com cooperadores só junto às 'costuras' do toro
    for t in (32, 64, 128):
        m = t - 8
        assert (inv[t][c - m:c + m + 1, c - m:c + m + 1] == D).all(), t
    assert (inv[162] == inv[163]).all() and not (inv[161] == inv[162]).all()
    r, cc = np.where(inv[170] == C)
    dist = np.maximum(np.minimum(abs(r - c), L - abs(r - c)), np.minimum(abs(cc - c), L - abs(cc - c)))
    assert dist.min() >= c - 4, 'cooperador remanescente longe da costura'
    # cruz: congela em t = 151, ocupando menos de 3% da rede, com a simetria do quadrado
    assert (cruz[151] == cruz[152]).all() and not (cruz[150] == cruz[151]).all()
    g = cruz[170]
    assert (g == g[::-1]).all() and (g == g.T).all() and (g == D).mean() < 0.03
    print(f'  invasão: frente completa, congela em t = 162 com {len(r)} cooperadores nas '
          f'costuras do toro; cruz: congela em t = 151 ({(g == D).mean():.1%} da rede)')


def conferir_aleatoria(nome, seq):
    s, rho_ref = SEMENTES[nome]
    rho = np.mean([n_coop(g) / g.size for g in seq[-500:]])
    assert abs(rho - rho_ref) < 1e-4, (nome, rho, rho_ref)
    print(f'  semente {s} ({nome}): rho = {rho:.5f}, igual ao da validação')


# ==============================================================================
# PAINÉIS DA DISSERTAÇÃO
# ==============================================================================
def painel_desertor(seqs):
    rot = {1.10: r'$b=1{,}10$' '\n' r'($b<6/5$)',
           1.30: r'$b=1{,}30$' '\n' r'($6/5<b<7/5$)',
           1.50: r'$b=1{,}50$' '\n' r'($7/5<b<8/5$)'}
    ntempos = {1.10: 3, 1.30: 4, 1.50: 3}
    fig, axs = E.figura(3, 5, altura=8.6, largura=0.85,
                        gridspec_kw={'width_ratios': [1.25, 1, 1, 1, 1]})
    for i, (b, seq) in enumerate(seqs.items()):
        L = seq[0].shape[0]
        j0 = L // 2 - 3
        axs[i, 0].axis('off')
        axs[i, 0].text(0.5, 0.5, rot[b], ha='center', va='center', fontsize=E.TAM_NUMERO,
                       transform=axs[i, 0].transAxes)
        for t in range(4):
            ax = axs[i, t + 1]
            if t < ntempos[b]:
                desenhar(ax, seq[t], (j0, j0 + 7, j0, j0 + 7), grade=True,
                         titulo=rf'$t={t}$')
            else:
                ax.axis('off')
    E.salvar(fig, 'estrutura_desertor_unico')


def painel_caleidoscopio(seq):
    fig, axs = E.figura(2, 2, altura=12.4, largura=0.8)
    for ax, t in zip(axs.ravel(), (32, 64, 124, 128)):
        desenhar(ax, seq[t], titulo=rf'$t={t}$')
    E.salvar(fig, 'estrutura_caleidoscopio')


def painel_invasao_cruz(seqs):
    tempos = (32, 64, 128, 170)
    rot = {1.70: r'(a) $b=1{,}70$' '\n' r'($5/3<b<7/4$)',
           1.90: r'(b) $b=1{,}90$' '\n' r'($7/4<b<2$)'}
    fig, axs = E.figura(2, 5, altura=7.4, largura=1.0,
                        gridspec_kw={'width_ratios': [0.95, 1, 1, 1, 1]})
    for i, (b, seq) in enumerate(seqs.items()):
        axs[i, 0].axis('off')
        axs[i, 0].text(0.5, 0.5, rot[b], ha='center', va='center', fontsize=E.TAM_NUMERO,
                       transform=axs[i, 0].transAxes)
        for j, t in enumerate(tempos):
            desenhar(axs[i, j + 1], seq[t], titulo=rf'$t={t}$')
    E.salvar(fig, 'estrutura_invasao_cruz')


def painel_caminhante(seq, janela):
    fig, axs = E.figura(1, 4, altura=4.4, largura=0.75)
    for t, ax in enumerate(axs):
        desenhar(ax, seq[t], janela, grade=True, titulo=rf'$t={t}$')
    E.salvar(fig, 'estrutura_caminhante')


def painel_big_bang(seq):
    tempos = (0, 5, 6, 7, 8, 9, 14, 16, 30)
    fig, axs = E.figura(3, 3, altura=16.6, largura=1.0)
    for ax, t in zip(axs.ravel(), tempos):
        desenhar(ax, seq[t], grade=True, titulo=rf'$t={t}$')
    E.salvar(fig, 'estrutura_big_bang')


def painel_aleatoria(seqs):
    tempos = (0, 1, 2, 3, 30, 2000)
    rot = {'coexistencia': 'coexistência', 'extincao': 'extinção',
           'caminhante': 'caminhante'}
    fig, axs = E.figura(3, 7, altura=7.6, largura=1.0,
                        gridspec_kw={'width_ratios': [0.9] + [1] * 6})
    for i, (nome, seq) in enumerate(seqs.items()):
        axs[i, 0].axis('off')
        axs[i, 0].text(0.5, 0.5, rot[nome] + '\n' + rf'(semente {SEMENTES[nome][0]})',
                       ha='center', va='center', fontsize=E.TAM_ANOTACAO,
                       transform=axs[i, 0].transAxes)
        for j, t in enumerate(tempos):
            desenhar(axs[i, j + 1], seq[t], destacar=True,
                     titulo=rf'$t={t}$' if i == 0 else None)
    E.salvar(fig, 'validacao_aleatoria')


# ==============================================================================
def main(argv=None):
    todas = ['desertor_unico', 'caleidoscopio', 'invasao_cruz', 'caminhante', 'big_bang',
             'aleatoria']
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('estruturas', nargs='*', default=todas, help=' '.join(todas))
    ap.add_argument('--sem-quadros', action='store_true')
    ap.add_argument('--sem-paineis', action='store_true')
    ap.add_argument('--png', action='store_true', help='quadros em PNG (padrão: PDF vetorial)')
    ap.add_argument('--saida', default=os.path.join(E.AQUI, 'exemplos'))
    a = ap.parse_args(argv)
    E.aplicar()
    quadros = not a.sem_quadros

    if 'desertor_unico' in a.estruturas:
        print('desertor único')
        seqs = {b: desertor_unico(21, b, 6) for b in (1.10, 1.30, 1.50)}
        conferir_desertor(seqs)
        if quadros:
            for b, seq in seqs.items():
                n = {1.10: 3, 1.30: 4, 1.50: 3}[b]
                gravar_quadros(seq, os.path.join(a.saida, 'desertor_unico', f'b_{b:.2f}'), b,
                               janela=(7, 14, 7, 14), grade=True, png=a.png, tempos=range(n))
        if not a.sem_paineis:
            painel_desertor(seqs)

    if 'caleidoscopio' in a.estruturas:
        print('caleidoscópio (L=301, b=1,65)')
        seq = desertor_unico(301, 1.65, 128)
        conferir_caleidoscopio(seq)
        if quadros:
            gravar_quadros(seq, os.path.join(a.saida, 'caleidoscopio'), 1.65, png=a.png)
        if not a.sem_paineis:
            painel_caleidoscopio(seq)

    if 'invasao_cruz' in a.estruturas:
        print('invasão (b=1,70) e cruz diagonal (b=1,90), L=301')
        seqs = {b: desertor_unico(301, b, 170) for b in (1.70, 1.90)}
        conferir_invasao_cruz(seqs)
        if quadros:
            for b, nome in ((1.70, 'invasao'), (1.90, 'cruz_diagonal')):
                gravar_quadros(seqs[b], os.path.join(a.saida, nome), b, png=a.png)
        if not a.sem_paineis:
            painel_invasao_cruz(seqs)

    if 'caminhante' in a.estruturas:
        print('caminhante (b=1,65)')
        L = 21
        seq = evoluir(caminhante_livro(L, 12, 8), 1.65, 6)
        conferir_caminhante(seq)
        janela = (7, 18, 6, 14)
        if quadros:
            gravar_quadros(seq, os.path.join(a.saida, 'caminhante'), 1.65, janela=janela,
                           grade=True, png=a.png)
        if not a.sem_paineis:
            painel_caminhante(seq, janela)

    if 'big_bang' in a.estruturas:
        print('big bang (L=51, b=1,65)')
        seq = big_bang(30)
        conferir_big_bang(seq)
        conferir_big_bang_separacoes()
        if quadros:
            gravar_quadros(seq, os.path.join(a.saida, 'big_bang'), 1.65, grade=True,
                           png=a.png)
        if not a.sem_paineis:
            painel_big_bang(seq)

    if 'aleatoria' in a.estruturas:
        print('condição inicial aleatória (L=100, b=1,65, 2000 passos)')
        seqs = {}
        for nome, (s, _) in SEMENTES.items():
            seqs[nome] = aleatoria(s)
            conferir_aleatoria(nome, seqs[nome])
            if quadros:
                tempos = list(range(0, 61)) + list(range(100, 2001, 100))
                gravar_quadros(seqs[nome], os.path.join(a.saida, 'aleatoria',
                                                        f'{nome}_semente_{s}'),
                               1.65, destacar=True, png=a.png, tempos=tempos)
        if not a.sem_paineis:
            painel_aleatoria(seqs)


if __name__ == '__main__':
    main()
