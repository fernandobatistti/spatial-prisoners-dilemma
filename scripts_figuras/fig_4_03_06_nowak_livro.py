"""
Figuras 4.3 a 4.6 e Tabela 4.2 — validação do motor (engine_v2.py) contra o Capítulo 9 de
Nowak (2006), "Spatial games".

    python fig_4_03_06_nowak_livro.py                    # todas as figuras
    python fig_4_03_06_nowak_livro.py fig9_2 fig9_12     # só algumas (nomes em CONFIG)
    python fig_4_03_06_nowak_livro.py --quadros fig9_7   # também os quadros do próprio motor, em PDF

Entram no texto: 9.2 (Figura 4.3 e Tabela 4.2), 9.7 (Figura 4.4), 9.10 e 9.11 juntas
(Figura 4.5, nowak_fig9_10_11.pdf) e 9.12 (Figura 4.6). As demais (9.3, 9.4, 9.6, 9.8, 9.9) já
têm equivalente nas Figuras 2.12 a 2.15 e na Tabela 4.1; o programa as gera e confere igualmente.

Toda a dinâmica é a do motor: este programa só (1) configura o engine_v2.py para cada figura
do livro, (2) chama engine_v2.executar_simulacao(), (3) lê o que o motor gravou (o CSV de cada
passo e os estados pedidos em SALVAR_ESTADOS_EM) e (4) desenha a figura e confere, por
programa, o que o livro afirma sobre ela, citando a página. O motor roda com VALIDACAO = True,
o código de cores do livro (p. 149): azul = C que era C, vermelho = D que era D,
verde = C que era D, amarelo = D que era C, sempre em relação ao passo anterior.

Parâmetros comuns, os do livro: imitar o melhor, atualização síncrona, sem autointeração,
toro, R = 1, S = 0, T = b, P = epsilon = 1e-4 (o livro usa epsilon -> 0), sem mutação.
Vizinhança de Moore, exceto na Figura 9.12 (von Neumann).

Saídas:
    nowak_livro/<figura>/v2_.../                o que o motor grava (CSV, estados, checkpoints e,
                                                com --quadros, os quadros em PDF)
    ../figuras/nowak_<figura>.pdf               a figura, vetorial, no estilo da dissertação
    resultados_verificacao/nowak_livro.txt      as conferências, com a página do livro (só na rodada
                                                completa, sem nomes de figura)
"""
import csv
import os
import sys

import numpy as np
import matplotlib.patches as patches
from matplotlib.path import Path
from matplotlib.patches import Patch

import estilo as E
import engine_v2 as M

E.aplicar()

C, D = M.INDICE_C, M.INDICE_D
AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'nowak_livro')
SAIDA_TXT = os.path.join(AQUI, 'resultados_verificacao', 'nowak_livro.txt')
QUADROS = '--quadros' in sys.argv
COR = {'CC': E.COOPERADOR, 'DD': E.DESERTOR, 'DC': '#00a651', 'CD': '#ffd400'}

# Big bang: os mesmos dois caminhantes da Figura 2.15 (engine_exemplos.py), em L = 51, como
# (linha, coluna); a contagem de cooperadores em alguns instantes é a dos quadros originais.
BB_L = 51
BB_CELULAS = ([(17, 29), (18, 29)] + [(r, c) for r in (19, 20) for c in range(26, 30)]
              + [(r, c) for r in (32, 33) for c in range(21, 25)] + [(34, 21), (35, 21)])
BB_NC = {5: 20, 6: 20, 7: 14, 8: 24, 9: 52, 14: 186, 16: 124, 30: 398}

# ------------------------------------------------------------------------------ CONFIGURAÇÃO
# Condição inicial da Fig. 9.2: o texto do livro (p. 148) diz metade de cooperadores; a legenda
# (p. 151) diz 10 % de cooperadores, exceto em b = 1,70 (50 %). Com 10 % nenhum dos painéis de
# b >= 1,35 é reproduzido e com 50 % o de b = 1,70 também não; com 90 % de cooperadores (10 % de
# desertores) os sete são. O programa imprime a tabela das três leituras.
CONFIG = {
    'fig9_2':  dict(livro='Figura 9.2 (p. 150-151)', L=100, T=300, semente=1, p_coop=0.90,
                    bs=[1.10, 1.15, 1.24, 1.35, 1.55, 1.65, 1.70], sensibilidade=(0.10, 0.50, 0.90)),
    'fig9_3':  dict(livro='Figura 9.3 (p. 152)', L=7, bs=[1.10, 1.30, 1.50, 1.65], tempos=[0, 1, 2, 3]),
    'fig9_4':  dict(livro='Figura 9.4 (p. 153)', L=11, bs=[1.45, 1.55, 2.00, 2.70], tempos=[0, 1, 2]),
    'fig9_6':  dict(livro='Figura 9.6 (p. 156-157)', L=301, b=1.65, tempos=[64, 124, 128]),
    'fig9_7':  dict(livro='Figura 9.7 (p. 158)', L=69, b=1.65, tempos=[0, 20, 30, 2000]),
    'fig9_8':  dict(livro='Figura 9.8 (p. 159)', L=12, b=1.65, tempos=[0, 1, 2, 3]),
    'fig9_9':  dict(livro='Figura 9.9 (p. 160)', b=1.65, tempos=[0, 8, 14, 30]),
    'fig9_10': dict(livro='Figura 9.10 (p. 161)', L=301, b=1.65, T=151),
    'fig9_11': dict(livro='Figura 9.11 (p. 161)', L=301, b=1.55, T=151),
    'fig9_10_11': dict(livro='Figuras 9.10 e 9.11 juntas (p. 161)', partes=('fig9_10', 'fig9_11')),
    'fig9_12': dict(livro='Figura 9.12 (p. 163)', L=69, b=1.35, tempos=[30, 50, 200, 20000]),
    'b1_90':   dict(livro='fora do livro (7/4 < b < 2; Seção 4.1)', L=101, b=1.90, tempos=[25, 50, 75, 100]),
}

linhas_txt = []


def out(s=''):
    print(s, flush=True)
    linhas_txt.append(s)


def confere(cond, texto):
    out(f"    [{'OK' if cond else 'FALHOU'}] {texto}")
    return cond


def txt(v, nd=2):
    return f'{v:.{nd}f}'.replace('.', ',')


# ------------------------------------------------------------------------------ O MOTOR
def celulas_cartesianas(lista_rc, L):
    """(linha, coluna) -> (x, y) no sistema do motor: x para a direita, y para cima, origem no
    centro (CONFIG_INVASORES tipo 'celulas')."""
    centro = (L - 1) / 2.0
    return [(c - centro, centro - r) for r, c in lista_rc]


def rodar(nome, L, b, T, tempos, mar, invasores=None, p_coop=0.0, vizinhanca='moore', semente=1):
    """Configura o engine_v2 e roda uma realização. Devolve ({t: (estado, anterior)}, série)."""
    M.TAMANHOS_REDE, M.CONFIG_SEMENTES, M.STEPS = [L], [semente], int(T)
    M.b, M.EPSILON_P = b, 1e-4
    M.TAXA_MUTACAO_C = M.TAXA_MUTACAO_D = 0.0
    M.K_FERMI, M.PROBABILIDADE_ATUALIZACAO = 0.0, 1.0
    M.PROPORCAO_RANDOM_BURACOS, M.CONFIG_BURACOS = 0.0, []
    M.PROPORCAO_RANDOM_COOPERADORES = p_coop
    M.ESTRATEGIA_MAR, M.ESTRATEGIA_INVASOR = mar, 1 - mar
    M.CONFIG_INVASORES = invasores or []
    M.TIPO_VIZINHANCA, M.PROFUNDIDADE_VIZINHANCA, M.TOPOLOGIA_TABULEIRO = vizinhanca, 1, 'toroide'
    M.CONTINUAR_SIMULACAO, M.PARADA_ANTECIPADA = False, True
    M.GERAR_FRAMES, M.FRAME_FORMATO, M.FRAME_SKIP = QUADROS, 'pdf', 1
    M.GERAR_MAPA_QUIMICO, M.VALIDACAO = False, True
    M.SALVAR_ESTADOS_EM = sorted(set(tempos) | {max(tempos)})
    M.PASTA_SAIDA = os.path.join(PASTA, nome)
    M.executar_simulacao()
    pasta_L = os.path.join(M.PASTA_SAIDA, M.nome_experimento(), 'data', f'L_{L}')
    z = np.load(os.path.join(pasta_L, f'estados_semente_{semente}.npz'))
    est = {t: (z[f't{t}'], z[f't{t}_anterior']) for t in M.SALVAR_ESTADOS_EM}
    with open(os.path.join(pasta_L, f'log_semente_{semente}.csv'), encoding='utf-8') as f:
        lin = list(csv.DictReader(f, delimiter=';'))
    serie = {k: np.array([float(r[k]) for r in lin]) for k in ('step', 'rho_c', 'atividade', 'frac_c')}
    return est, serie


def um_desertor():
    return [{'tipo': 'cartesiano', 'x': 0, 'y': 0, 'tamanho': 1}]


def bloco3():
    return [{'tipo': 'cartesiano', 'x': 0, 'y': 0, 'tamanho': 3}]


def periodo(estados):
    ult = estados[-1]
    return next((k for k in range(1, len(estados)) if np.array_equal(estados[-1 - k], ult)), 0)


def simetrico_d4(g):
    return all(np.array_equal(g, h) for h in (np.rot90(g), np.rot90(g, 2), np.rot90(g, 3),
                                              g[::-1], g[:, ::-1], g.T))


# ------------------------------------------------------------------------------ DESENHO
def _corridas(m):
    verts, codes = [], []
    for r in range(m.shape[0]):
        d = np.diff(np.concatenate(([False], m[r], [False])).astype(np.int8))
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            verts += [(a, r), (b, r), (b, r + 1), (a, r + 1), (a, r)]
            codes += [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
    return Path(verts, codes) if verts else None


def desenhar4(ax, g, ant, titulo=None, grade=False):
    """Estado g no código de cores do livro, em relação a ant; um retângulo vetorial por
    corrida de sítios iguais, como nas figuras do Cap. 2."""
    nl, nc = g.shape
    ax.add_patch(patches.Rectangle((0, 0), nc, nl, facecolor=COR['DD'], lw=0, zorder=1))
    for m, k in (((ant == C) & (g == C), 'CC'), ((ant == D) & (g == C), 'DC'), ((ant == C) & (g == D), 'CD')):
        p = _corridas(m)
        if p is not None:
            ax.add_patch(patches.PathPatch(p, facecolor=COR[k], lw=0, zorder=2))
    if grade:
        for x in range(1, nc):
            ax.plot([x, x], [0, nl], color='white', lw=0.35, zorder=3)
        for y in range(1, nl):
            ax.plot([0, nc], [y, y], color='white', lw=0.35, zorder=3)
    ax.add_patch(patches.Rectangle((0, 0), nc, nl, fill=False, edgecolor=E.PRETO, lw=0.5, zorder=5))
    ax.set_xlim(-0.01 * nc, 1.01 * nc)
    ax.set_ylim(1.01 * nl, -0.01 * nl)
    ax.set_aspect('equal')
    ax.axis('off')
    if titulo:
        ax.set_title(titulo, fontsize=E.TAM_NUMERO, pad=2)


def legenda4(fig):
    fig.legend(handles=[Patch(facecolor=COR['CC'], edgecolor='k', lw=0.4, label='C que era C'),
                        Patch(facecolor=COR['DD'], edgecolor='k', lw=0.4, label='D que era D'),
                        Patch(facecolor=COR['DC'], edgecolor='k', lw=0.4, label='C que era D'),
                        Patch(facecolor=COR['CD'], edgecolor='k', lw=0.4, label='D que era C')],
               loc='outside lower center', ncol=4, fontsize=E.TAM_NUMERO)


def painel(nome, est, tempos, linhas=1, grade=False):
    n = len(tempos)
    if linhas == 1:
        fig, axs = E.figura(1, n, altura=5.6 if n > 3 else 6.4)
    else:
        fig, axs = E.figura(linhas, (n + 1) // 2, altura=13.0, largura=0.72)
    for ax, t in zip(np.ravel(axs), tempos):
        desenhar4(ax, *est[t], titulo=rf'$t={t:,}$'.replace(',', r'\,') if t >= 10000 else rf'$t={t}$', grade=grade)
    legenda4(fig)
    E.salvar(fig, f'nowak_{nome}')


# ------------------------------------------------------------------------------ FIGURAS
def fig9_2(cf):
    fig, axs = E.figura(2, 4, altura=9.6)
    rhos = {}
    for frac in sorted(set(cf['sensibilidade']) | {cf['p_coop']}):
        for b in cf['bs']:
            est, s = rodar(f"fig9_2/C{int(round(frac * 100))}", cf['L'], b, cf['T'], [cf['T']],
                           mar=D, p_coop=frac, semente=cf['semente'])
            rhos[(frac, b)] = (s['rho_c'][-100:].mean(), s['atividade'][-1] > 0)
            if frac == cf['p_coop']:
                ax = axs.ravel()[cf['bs'].index(b)]
                desenhar4(ax, *est[cf['T']], titulo=rf'$b={E.num(b, 2)}$')
    axs.ravel()[-1].axis('off')
    legenda4(fig)
    E.salvar(fig, 'nowak_fig9_2')
    f = cf['p_coop']
    for b in cf['bs']:
        rho, muda = rhos[(f, b)]
        if b <= 1.55:
            confere(rho > 0.5, f'b = {txt(b)}: cooperadores dominam (ρ_C = {txt(rho, 3)}; p. 151)')
        elif abs(b - 1.65) < 1e-9:
            confere(0.25 <= rho <= 0.35, f'b = 1,65: frequência média de cooperadores = {txt(rho, 3)}, '
                    f'"sempre muito próxima de 0,30" (p. 151)')
        else:
            confere(not muda and 0 < rho < 0.2, f'b = 1,70: padrão estático, maioria de desertores, '
                    f'alguns aglomerados de cooperadores (ρ_C = {txt(rho, 3)}; p. 151)')
    out('    sensibilidade à condição inicial (ρ_C médio nos 100 últimos passos; * = ainda muda):')
    out('      C inicial | ' + ' | '.join(f'b = {txt(b)}' for b in cf['bs']))
    for frac in cf['sensibilidade']:
        out(f'      {frac:>9.0%} | ' + ' | '.join(
            f"{txt(rhos[(frac, b)][0], 3) + ('*' if rhos[(frac, b)][1] else ' '):>8}" for b in cf['bs']))


def fig9_3(cf):
    esperado = {1.10: (2, 'período 2: 1D → 9D → 1D (b < 6/5)'),
                1.30: (3, 'período 3: 1D → 9D → 5D → 1D (6/5 < b < 7/5)'),
                1.50: (1, '9D estável (7/5 < b < 8/5)')}
    fig, axs = E.figura(len(cf['bs']), len(cf['tempos']), altura=3.2 * len(cf['bs']), largura=0.8)
    for i, b in enumerate(cf['bs']):
        L = cf['L'] if b < 1.6 else 13
        est, _ = rodar(f'fig9_3/b{b:.2f}', L, b, 12, range(13), mar=C, invasores=um_desertor())
        for j, t in enumerate(cf['tempos']):
            desenhar4(axs[i, j], *est[t], grade=True,
                      titulo=(rf'$b={E.num(b, 2)}$, $t={t}$' if j == 0 else rf'$t={t}$'))
        nD = [int((est[t][0] == D).sum()) for t in range(13)]
        if b in esperado:
            k, descr = esperado[b]
            confere(periodo([est[t][0] for t in range(13)]) == k,
                    f'b = {txt(b)}: {descr}; desertores em t = 0..3: {nD[:4]} (p. 152-153)')
        else:
            confere(nD[2] == 25 and nD[3] > 25, f'b = {txt(b)}: o 9D cresce para 25 desertores e continua '
                    f'(8/5 < b; p. 153)')
    legenda4(fig)
    E.salvar(fig, 'nowak_fig9_3')


def fig9_4(cf):
    textos = {1.45: 'b < 3/2: o 9C cresce uniformemente',
              1.55: '3/2 < b < 5/3: cresce só ao longo das linhas; em t = 1, 21 cooperadores',
              2.00: '5/3 < b < 8/3: o 9C fica estável',
              2.70: 'b > 8/3: o 9C desaparece em dois passos'}
    fig, axs = E.figura(len(cf['bs']), len(cf['tempos']), altura=3.0 * len(cf['bs']), largura=0.7)
    for i, b in enumerate(cf['bs']):
        est, _ = rodar(f'fig9_4/b{b:.2f}', cf['L'], b, max(cf['tempos']), cf['tempos'], mar=D, invasores=bloco3())
        for j, t in enumerate(cf['tempos']):
            desenhar4(axs[i, j], *est[t], grade=True,
                      titulo=(rf'$b={E.num(b, 2)}$, $t={t}$' if j == 0 else rf'$t={t}$'))
        nC = [int((est[t][0] == C).sum()) for t in cf['tempos']]
        ok = {1.45: nC[1:] == [25, 49], 1.55: nC[1] == 21 and nC[2] > 21,
              2.00: nC[1:] == [9, 9], 2.70: nC[2] == 0}[b]
        confere(ok, f'b = {txt(b)}: {textos[b]}; cooperadores em t = 0, 1, 2: {nC} (p. 153-154)')
    legenda4(fig)
    E.salvar(fig, 'nowak_fig9_4')


def fig9_6(cf):
    est, _ = rodar('fig9_6', cf['L'], cf['b'], max(cf['tempos']), cf['tempos'], mar=C, invasores=um_desertor())
    painel('fig9_6', est, cf['tempos'])
    for t in cf['tempos']:
        g = est[t][0]
        rr, cc = np.where(g == D)
        lado = (rr.max() - rr.min() + 1, cc.max() - cc.min() + 1)
        borda = np.concatenate([g[rr.min(), cc.min():cc.max() + 1], g[rr.max(), cc.min():cc.max() + 1],
                                g[rr.min():rr.max() + 1, cc.min()], g[rr.min():rr.max() + 1, cc.max()]])
        frac_d = np.mean(borda == D)
        out(f'    t = {t}: região de desertores {lado[0]} × {lado[1]}; fração D na borda {txt(frac_d)}')
        if (t & (t - 1)) == 0:
            confere(frac_d == 1.0 and lado == (2 * t + 1, 2 * t + 1),
                    f't = {t} (potência de 2): quadrado de lado 2t + 1 com bordas retas (p. 155, Fig. 9.6)')
    confere(simetrico_d4(est[max(cf['tempos'])][0]), 'a simetria inicial não se quebra (p. 155)')


def fig9_7(cf):
    est, s = rodar('fig9_7', cf['L'], cf['b'], max(cf['tempos']), cf['tempos'], mar=C, invasores=um_desertor())
    painel('fig9_7', est, cf['tempos'], linhas=2)
    t = max(cf['tempos'])
    confere(simetrico_d4(est[t][0]), f't = {t}: padrão ainda simétrico, "a simetria nunca se quebra" (p. 155)')
    confere(s['atividade'][-1] > 0, f't = {t}: o caleidoscópio ainda muda (p. 158)')


def fig9_8(cf):
    L = cf['L']
    r, c = L // 2, L // 2 - 2                               # começa embaixo: anda para cima
    cel = [(r + i, c + j) for i in (0, 1) for j in range(4)] + [(r + 2, c + 3), (r + 3, c + 3)]
    inv = [{'tipo': 'celulas', 'celulas': celulas_cartesianas(cel, L)}]
    est, s = rodar('fig9_8', L, cf['b'], max(cf['tempos']), cf['tempos'], mar=D, invasores=inv)
    painel('fig9_8', est, cf['tempos'], grade=True)
    nC = [int((est[t][0] == C).sum()) for t in cf['tempos']]
    confere(nC == [10] * len(nC), f'o caminhante mantém 10 cooperadores em t = {cf["tempos"]} (p. 159)')


def fig9_9(cf):
    inv = [{'tipo': 'celulas', 'celulas': celulas_cartesianas(BB_CELULAS, BB_L)}]
    tempos = sorted(set(cf['tempos']) | set(BB_NC))
    est, _ = rodar('fig9_9', BB_L, cf['b'], max(tempos), tempos, mar=D, invasores=inv)
    painel('fig9_9', est, cf['tempos'])
    confere(all(int((est[t][0] == C).sum()) == n for t, n in BB_NC.items()),
            'a colisão de dois caminhantes gera o "big bang" (p. 159); contagens iguais às da Fig. 2.15')


def um_instante(nome, cf, texto):
    est, _ = rodar(nome, cf['L'], cf['b'], cf['T'], [0, cf['T']], mar=D, invasores=bloco3())
    fig, ax = E.figura(1, 1, altura=8.0, largura=0.6)
    desenhar4(ax, *est[cf['T']], titulo=rf'$b={E.num(cf["b"], 2)}$, $t={cf["T"]}$')
    legenda4(fig)
    E.salvar(fig, f'nowak_{nome}')
    n0, nT = int((est[0][0] == C).sum()), int((est[cf['T']][0] == C).sum())
    confere(nT > 100 * n0, f'{texto}: de {n0} para {nT} cooperadores em t = {cf["T"]} (p. 161)')


def fig9_10(cf):
    um_instante('fig9_10', cf, 'um 3 × 3 de cooperadores invade (8/5 < b < 5/3)')


def fig9_11(cf):
    um_instante('fig9_11', cf, 'um 3 × 3 de cooperadores invade (3/2 < b < 8/5)')


def fig9_10_11(cf):
    fig, axs = E.figura(1, 2, altura=8.0)
    for ax, (rot, nome) in zip(axs, (('(a)', 'fig9_10'), ('(b)', 'fig9_11'))):
        c = CONFIG[nome]
        est, _ = rodar(nome, c['L'], c['b'], c['T'], [0, c['T']], mar=D, invasores=bloco3())
        desenhar4(ax, *est[c['T']], titulo=rf'{rot} $b={E.num(c["b"], 2)}$, $t={c["T"]}$')
        out(f'    {rot} b = {txt(c["b"])}: {int((est[c["T"]][0] == C).sum())} cooperadores em t = {c["T"]}')
    legenda4(fig)
    E.salvar(fig, 'nowak_fig9_10_11')


def fig9_12(cf):
    est, s = rodar('fig9_12', cf['L'], cf['b'], max(cf['tempos']), cf['tempos'], mar=C,
                   invasores=um_desertor(), vizinhanca='neumann')
    painel('fig9_12', est, cf['tempos'], linhas=2)
    t = max(cf['tempos'])
    confere(simetrico_d4(est[t][0]), f'von Neumann, t = {t}: padrão simétrico (p. 162)')
    confere(s['atividade'][-1] > 0, f'von Neumann, t = {t}: o caleidoscópio ainda muda (p. 162-163)')


def b1_90(cf):
    est, _ = rodar('b1_90', cf['L'], cf['b'], max(cf['tempos']), cf['tempos'], mar=C, invasores=um_desertor())
    painel('b1_90', est, cf['tempos'])
    nC = [int((est[t][0] == C).sum()) for t in cf['tempos']]
    out(f'    7/4 < b < 2 (fora do livro): cooperadores em t = {cf["tempos"]}: {nC} de {cf["L"] ** 2}')


FUNCOES = {k: globals()[k] for k in CONFIG}


def main(nomes):
    os.makedirs(PASTA, exist_ok=True)
    falhas = 0
    for nome in nomes:
        out(f'\n{nome} — {CONFIG[nome]["livro"]}')
        n0 = sum('[FALHOU]' in l for l in linhas_txt)
        FUNCOES[nome](CONFIG[nome])
        falhas += sum('[FALHOU]' in l for l in linhas_txt) - n0
    out(f'\n{"tudo conferido" if not falhas else f"{falhas} conferência(s) falharam"}.')
    if list(nomes) != list(CONFIG):                 # rodada parcial: não apaga o registro das outras figuras
        print('  rodada parcial: resultados_verificacao/nowak_livro.txt não foi mudado')
        return
    os.makedirs(os.path.dirname(SAIDA_TXT), exist_ok=True)
    with open(SAIDA_TXT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas_txt) + '\n')


if __name__ == '__main__':
    pedidos = [a for a in sys.argv[1:] if not a.startswith('--')] or list(CONFIG)
    main(pedidos)
