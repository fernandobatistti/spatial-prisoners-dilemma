"""
Figura 5.2 (Seção 5.1.2): o limiar dinâmico p*_c(b), com o intervalo sem ajuste e a estimativa de ponto da
Tabela 5.1, sobre os limiares k/m e o limiar geométrico p_c.

    python tabelas_limiar.py           # antes, uma vez: grava resultados_verificacao/tabelas_limiar.json
    python fig_5_02_diagrama_limiar.py # segundos; só lê o JSON

(a) Todos os valores de b, de 1 a 7/4, com p de 0 a p_c. (b) e (c): os mesmos dados perto dos degraus, entre
1 e 4/3 e entre 4/3 e 5/3. Para cada b:
  - barra cinza: o intervalo sem ajuste, do cruzamento do território do maior par de tamanhos à cota p0
    (indecisas = travadas); pontilhado: até a cota sem teto, com os desfechos do Teste 6, quando ela é maior (só
    em b = 1,633);
  - ponto preto (sete tamanhos) ou círculo aberto (só L = 51 a 401): a estimativa de ponto, com a sua barra;
    em b = 1,07 e 1,29, os dois b com sete tamanhos entre 1 e 4/3, também a estimativa com só L = 51 a 401
    (quatro tamanhos), em círculo aberto deslocado DX para a direita: os vizinhos deles têm só esses quatro
    tamanhos, e assim os degraus em 8/7 e 5/4 se comparam com o mesmo número de tamanhos;
  - traço horizontal: o intervalo k/m em que o valor vale, já que a dinâmica é constante por partes em b.
Acima de 5/3, nenhuma realização invade, nem sem buracos: o traço fica em p = 0. As linhas verticais
pontilhadas são os limiares k/m; a tracejada horizontal, p_c = 0,592746. Não refaz nenhuma conta: os números
são os de tabelas_limiar.py.
"""
import json
import os
import sys
from fractions import Fraction

import numpy as np

import estilo as E

E.aplicar()
AQUI = os.path.dirname(os.path.abspath(__file__))
ARQ = os.path.join(AQUI, 'resultados_verificacao', 'tabelas_limiar.json')
if not os.path.exists(ARQ):
    sys.exit(f'[ERRO] não achei {os.path.relpath(ARQ, AQUI)}: rode antes  python tabelas_limiar.py')
JS = json.load(open(ARQ, encoding='utf-8'))
J, P_C = JS['b'], JS['p_c']

RAZOES = [Fraction(8, 7), Fraction(7, 6), Fraction(6, 5), Fraction(5, 4), Fraction(4, 3), Fraction(7, 5),
          Fraction(3, 2), Fraction(8, 5), Fraction(5, 3), Fraction(7, 4)]
LIM = [1.0] + [float(r) for r in RAZOES]
DX = 0.008           # deslocamento, em b, do círculo de quatro tamanhos em b = 1,07 e 1,29
B_QUATRO = (1.07, 1.29)   # b com sete tamanhos cujos vizinhos (1,155 a 1,24) têm só L = 51 a 401


def intervalo_km(b):
    """O intervalo entre limiares k/m que contém b."""
    for a, c in zip(LIM[:-1], LIM[1:]):
        if a < b < c:
            return a, c
    return None


def desenhar(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    for r in RAZOES:
        if not xlim[0] < float(r) < xlim[1] + 1e-9:
            continue
        ax.axvline(float(r), color=E.CINZA_CLARO, ls=':', lw=0.7, zorder=0)
        y = 1.12 if r == Fraction(7, 6) else 1.01        # 8/7 e 7/6 ficam perto demais: um acima do outro
        ax.text(float(r), y, rf'${r.numerator}/{r.denominator}$', transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=E.TAM_ANOTACAO, color=E.CINZA_ESCURO)
    for chave, d in J.items():
        b = float(chave)
        sete = max(d['Ls']) > 401
        a, c = intervalo_km(b)
        ax.plot([a, c], [d['ponto']] * 2, '-', color=E.PRETO if sete else E.CINZA_MEDIO, lw=0.7, zorder=2)
        ax.plot([b, b], [d['cruzamento_final'], d['cota']], '-', color=E.CINZA, lw=3.2, solid_capstyle='butt',
                zorder=1)
        if d['cota_qualquer_teto'] is not None and d['cota_qualquer_teto'] > d['cota']:
            ax.plot([b, b], [d['cota'], d['cota_qualquer_teto']], ':', color=E.CINZA_ESCURO, lw=0.9, zorder=1)
        ax.errorbar([b], [d['ponto']], yerr=[[d['barra']], [d['barra']]], fmt='o', ms=3.0,
                    color=E.PRETO if sete else E.CINZA_ESCURO, mfc=E.PRETO if sete else 'white', mew=0.9,
                    elinewidth=0.9, zorder=4)
        q = d.get('quatro_tamanhos') or [None, None]
        if sete and q[0] is not None and any(abs(b - x) < 1e-9 for x in B_QUATRO):
            ax.errorbar([b + DX], [q[0]], yerr=[[q[1]], [q[1]]], fmt='o', ms=3.0, color=E.CINZA_ESCURO,
                        mfc='white', mew=0.9, elinewidth=0.9, zorder=3)
    a, c = float(Fraction(5, 3)), float(Fraction(7, 4))
    ax.plot([a, c], [0, 0], '-', color=E.PRETO, lw=0.7, zorder=2)
    ax.plot([1.70], [0], 'x', color=E.PRETO, ms=4, mew=0.9, zorder=4)
    ax.grid(ls=':', axis='y')


fig = E.plt.figure(figsize=(E.LARGURA, 11.4 * E.CM))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])
ax_a = fig.add_subplot(gs[0, :])
ax_b = fig.add_subplot(gs[1, 0])
ax_c = fig.add_subplot(gs[1, 1])

desenhar(ax_a, (1.0, 1.755), (-0.02, 0.63))
ax_a.axhline(P_C, color=E.REFERENCIA, ls='--', lw=0.8, zorder=1)
ax_a.text(1.006, P_C - 0.012, r'$p_c$', ha='left', va='top', fontsize=E.TAM_ANOTACAO)
ax_a.set_ylabel(r'Fração de buracos $p$')
ax_a.set_title(r'(a) todos os valores de $b$', pad=24)

desenhar(ax_b, (1.0, float(Fraction(4, 3)) + 0.02), (0.339, 0.384))
ax_b.set_ylabel(r'Fração de buracos $p$')
ax_b.set_title(r'(b) entre $1$ e $4/3$', pad=24)

desenhar(ax_c, (float(Fraction(4, 3)) - 0.02, float(Fraction(5, 3)) + 0.02), (0.124, 0.236))
ax_c.set_title(r'(c) entre $4/3$ e $5/3$', pad=24)

for ax in (ax_a, ax_b, ax_c):
    ax.set_xlabel(r'Tentação $b$')
    E.virgula(ax)

h = [E.plt.Line2D([], [], ls='-', color=E.CINZA, lw=3.2, solid_capstyle='butt'),
     E.plt.Line2D([], [], ls=':', color=E.CINZA_ESCURO, lw=0.9),
     E.plt.Line2D([], [], ls='', marker='o', color=E.PRETO, ms=3.0),
     E.plt.Line2D([], [], ls='', marker='o', color=E.CINZA_ESCURO, mfc='white', ms=3.0, mew=0.9)]
rot = ['intervalo sem ajuste', 'até a cota sem teto', 'estimativa, sete tamanhos', r'estimativa, $L\le401$']
ax_a.legend(h, rot, loc='upper right', bbox_to_anchor=(1.0, 0.9), fontsize=E.TAM_ANOTACAO, ncol=2)

for chave, d in sorted(J.items(), key=lambda kv: float(kv[0])):
    q = d.get('quatro_tamanhos') or [None, None]
    print(f"b = {float(chave):.3f}: intervalo sem ajuste {d['cruzamento_final']:.4f} a {d['cota']:.4f} "
          f"(qualquer teto {d['cota_qualquer_teto']}); ponto {d['ponto']:.4f} ± {d['barra']:.4f}; L máximo {max(d['Ls'])}"
          + (f"; quatro tamanhos {q[0]:.4f} ± {q[1]:.4f} (círculo aberto)"
             if any(abs(float(chave) - x) < 1e-9 for x in B_QUATRO) else ''))
E.salvar(fig, 'limiar_diagrama')
