"""
Tabela 5.2 — efeito de cada limiar k/m sobre a invasão (fração de desfechos idênticos).

    python tab_5_02_efeito_limiares.py

Lê os JSON do Experimento A (limiar_dinamico_v3_moore1_eps1e-05_n09/resultados_b*.json,
gravados por varredura_limiar_dinamico.py) e NÃO simula nada. Leva poucos segundos.

O que calcula
-------------
Para cada par de valores consecutivos de b da varredura, compara o desfecho de cada
realização (0 = ancorou, 1 = alcançou, 2 = indeciso) nos pontos (L, p) comuns às duas grades.
A semente s gera o mesmo substrato nos dois valores de b, e entre dois b consecutivos há no
máximo um limiar k/m; como a dinâmica é constante por partes em b, toda diferença de desfecho
é atribuível a esse limiar. O par 1,225 x 1,24 (mesmo intervalo, nenhum limiar entre eles) é o
controle: tem de dar 100 %.

Atenção ao ler a tabela: as porcentagens são calculadas só sobre os pontos (L, p) comuns às
duas grades, e a faixa de p comum muda de par para par (a coluna "faixa de p" a mostra).

Saída: imprime a tabela e grava o mesmo texto em
resultados_verificacao/tab_5_02_efeito_limiares.txt.
"""
import json
import os
import sys
from fractions import Fraction

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')
SAIDA = os.path.join(AQUI, 'resultados_verificacao')
LIMIARES = sorted({Fraction(k, m) for m in range(1, 9) for k in range(9) if 1 < Fraction(k, m) <= 2})

linhas = []


def out(s=''):
    print(s)
    linhas.append(s)


def carregar(b):
    arq = os.path.join(PASTA, f'resultados_b{b:.4f}.json')
    d = json.load(open(arq))
    return {k: v for k, v in d.items() if not k.startswith('_')}


def main():
    arqs = sorted(f for f in os.listdir(PASTA) if f.startswith('resultados_b') and f.endswith('.json'))
    bs = sorted(float(f[len('resultados_b'):-5]) for f in arqs)
    if not bs:
        sys.exit(f'[ERRO] nenhum resultados_b*.json em {PASTA}')
    dados = {b: carregar(b) for b in bs}

    out('=' * 104)
    out('TABELA 5.2 — DESFECHOS IDÊNTICOS ENTRE VALORES CONSECUTIVOS DE b (Experimento A)')
    out('=' * 104)
    out(f"{'par de b':>15} | {'limiar(es) entre eles':>21} | {'pontos':>6} | {'faixa de p':>13} | "
        f"{'realiz.':>7} | {'idênticas':>9} | {'%':>6} | {'diferentes':>10}")
    out('-' * 104)
    for b1, b2 in zip(bs[:-1], bs[1:]):
        lim = [x for x in LIMIARES if b1 < x < b2]
        nome_lim = ', '.join(f'{x.numerator}/{x.denominator}' for x in lim) if lim else 'nenhum (controle)'
        comuns = sorted(k for k in dados[b1] if k in dados[b2])
        tot = iguais = 0
        pontos_iguais = 0
        ps = []
        for k in comuns:
            a1 = np.array(dados[b1][k]['alc'])
            a2 = np.array(dados[b2][k]['alc'])
            n = min(len(a1), len(a2))
            eq = int(np.sum(a1[:n] == a2[:n]))
            tot += n
            iguais += eq
            pontos_iguais += int(eq == n)
            ps.append(dados[b1][k]['p'])
        faixa = f'{min(ps):.2f}-{max(ps):.2f}' if ps else '--'
        out(f'{b1:>6} -> {b2:<6} | {nome_lim:>21} | {len(comuns):>6} | {faixa:>13} | {tot:>7} | '
            f'{iguais:>9} | {100 * iguais / tot:6.1f} | {tot - iguais:>10}')
        if not lim:
            out(f'{"":>15}   controle: {pontos_iguais}/{len(comuns)} pontos e {iguais}/{tot} '
                f'realizações idênticas semente a semente' + ('  OK' if iguais == tot else '  FALHOU'))
    out('-' * 104)
    out('pontos: (L, p) comuns às duas grades; as porcentagens só valem sobre essa faixa de p.')
    out('desfecho comparado com três classes: ancorou / alcançou / indeciso.')
    out('=' * 104)

    os.makedirs(SAIDA, exist_ok=True)
    with open(os.path.join(SAIDA, 'tab_5_02_efeito_limiares.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f'\n  -> {os.path.join(SAIDA, "tab_5_02_efeito_limiares.txt")}')


if __name__ == '__main__':
    main()
