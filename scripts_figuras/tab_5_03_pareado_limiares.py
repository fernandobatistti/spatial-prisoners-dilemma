"""
Tabela do confronto pareado ao cruzar cada limiar k/m, nos quatro tamanhos (Seção 5.1.5).

    python tab_5_03_pareado_limiares.py

Lê os JSON do experimento do limiar (limiar_dinamico_v3_moore1_eps1e-05_n09/) e não simula nada.
Os substratos são idênticos entre valores de b (mesma semente), de modo que cada realização pode ser
comparada consigo mesma dos dois lados de um limiar. Para cada limiar e cada L:
  - a célula (L, p) com mais pares discordantes: invasões antes e depois, quantas realizações passam
    a invadir (ganhou) e quantas deixam de invadir (perdeu), e o valor-p do teste exato de McNemar
    (bilateral, binomial sobre os pares discordantes);
  - o pior caso dos indecisos nessa célula: os indecisos recebem o desfecho que mais enfraquece a
    assimetria observada (a convenção da dissertação é indeciso = não alcançou);
  - quantas células têm ao menos um par discordante, e o menor valor-p corrigido por Bonferroni.
Grava o que imprime em resultados_verificacao/tab_5_03_pareado_limiares.txt.
"""
import glob
import io
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')
SAIDA = os.path.join(AQUI, 'resultados_verificacao', 'tab_5_03_pareado_limiares.txt')
PARES = [(1.07, 1.155, '8/7'), (1.155, 1.183, '7/6'), (1.183, 1.225, '6/5'),
         (1.225, 1.24, 'nenhum (controle)'), (1.24, 1.29, '5/4'), (1.367, 1.45, '7/5'),
         (1.55, 1.633, '8/5')]
TAMANHOS = (51, 101, 201, 401)
ORDEM_TEX = ('5/4', '7/5', '8/5', '6/5')     # 6/5 é o controle, sem deslocamento de p*_c


def carregar():
    D = {}
    for arq in sorted(glob.glob(os.path.join(PASTA, 'resultados_b*.json'))):
        b = float(os.path.basename(arq).split('_b')[1][:-5])
        d = json.load(open(arq, encoding='utf-8'))
        D[b] = {(e['L'], round(e['p'], 4)): np.array(e['alc']) for k, e in d.items() if not k.startswith('_')}
    if not D:
        sys.exit(f'[ERRO] nenhum resultados_b*.json em {PASTA}')
    return D


def mcnemar(g, l):
    return 1.0 if g + l == 0 else float(binomtest(g, g + l, 0.5).pvalue)


def contagens(a1, a2):
    """Tabela 3 x 3 dos desfechos (0 ancorou, 1 alcançou, 2 indeciso) nos dois lados."""
    return {(x, y): int(((a1 == x) & (a2 == y)).sum()) for x in (0, 1, 2) for y in (0, 1, 2)}


def pior_caso(c, g, l):
    """Ganhos e perdas no pior caso dos indecisos, contra o sentido da assimetria observada."""
    if g >= l:   # efeito a favor da invasão: indecisos antes viram alcance, depois viram ancoramento
        return c[(0, 1)], c[(1, 0)] + c[(1, 2)] + c[(2, 0)] + c[(2, 2)]
    return c[(0, 1)] + c[(2, 1)] + c[(0, 2)] + c[(2, 2)], c[(1, 0)]


def fmt_p(v):
    if v < 1e-3:
        e = int(np.floor(np.log10(v)))
        return f'{v / 10 ** e:.0f}e{e}'
    return f'{v:.3f}' if v < 0.1 else f'{v:.2f}'


def main():
    D = carregar()
    buf = io.StringIO()

    def out(s=''):
        print(s)
        buf.write(s + '\n')

    out('=' * 112)
    out('CONFRONTO PAREADO AO CRUZAR CADA LIMIAR k/m (experimento do limiar, 400 sementes comuns por célula)')
    out('desfecho: alcançou = 1; ancorou e indeciso contam como não alcançou (convenção da dissertação)')
    out('=' * 112)
    linhas_tex = {}
    for b1, b2, nome in PARES:
        comuns = sorted(set(D[b1]) & set(D[b2]))
        celulas = []
        for (L, p) in comuns:
            a1, a2 = D[b1][(L, p)], D[b2][(L, p)]
            n = min(len(a1), len(a2))
            a1, a2 = a1[:n], a2[:n]
            r1, r2 = a1 == 1, a2 == 1
            g, l = int((~r1 & r2).sum()), int((r1 & ~r2).sum())
            celulas.append(dict(L=L, p=p, n=n, antes=int(r1.sum()), depois=int(r2.sum()), g=g, l=l,
                                pv=mcnemar(g, l), c=contagens(a1, a2)))
        testadas = [c for c in celulas if c['g'] + c['l'] > 0]
        out(f'\n--- {nome}: b = {b1} -> {b2}   ({len(celulas)} células comuns; {len(testadas)} com pares discordantes)')
        out(f"  {'L':>4} {'p':>5} | {'antes':>5} {'depois':>6} | {'ganhou':>6} {'perdeu':>6} | {'McNemar':>8} |"
            f" {'pior caso dos indecisos':>26}")
        for L in TAMANHOS:
            cs = [c for c in celulas if c['L'] == L]
            if not cs:
                continue
            c = max(cs, key=lambda x: (x['g'] + x['l'], -abs(x['p'])))
            gw, lw = pior_caso(c['c'], c['g'], c['l'])
            pw = mcnemar(gw, lw)
            out(f"  {L:4d} {c['p']:5.2f} | {c['antes']:5d} {c['depois']:6d} | {c['g']:6d} {c['l']:6d} | "
                f"{fmt_p(c['pv']):>8} | {gw:5d} x {lw:<5d} p = {fmt_p(pw):>8}")
            if nome in ORDEM_TEX:
                def fp(v):
                    if v < 1e-3:
                        return '$<0{,}001$'
                    return (f"${v:.3f}$" if v < 0.1 else f"${v:.2f}$").replace('.', '{,}')
                pp = f"{c['p']:.2f}".replace('.', '{,}')
                linhas_tex.setdefault(nome, []).append(
                    f"        ${nome}$ & ${L}$ & ${pp}$ & ${c['antes']}$ & ${c['depois']}$ & "
                    f"${c['g']}$ & ${c['l']}$ & {fp(c['pv'])} & {fp(pw)} \\\\")
        if testadas:
            m = min(testadas, key=lambda x: x['pv'])
            out(f"  menor valor-p: {fmt_p(m['pv'])} (L = {m['L']}, p = {m['p']:.2f}); com Bonferroni sobre as "
                f"{len(testadas)} células: {fmt_p(min(1.0, m['pv'] * len(testadas)))}")
        mud = sum(c['g'] + c['l'] for c in celulas)
        out(f"  realizações que mudam de desfecho (alcançou/não), somadas sobre as células: {mud}")
    out('\n' + '=' * 112)
    out('Linhas da tabela em LaTeX (limiar, L, p, invasões antes, depois, ganhou, perdeu, valor-p,'
        ' valor-p no pior caso dos indecisos):')
    for i, nome in enumerate(ORDEM_TEX):
        if i:
            out('        \\addlinespace')
        for s in linhas_tex.get(nome, []):
            out(s)
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    open(SAIDA, 'w', encoding='utf-8').write(buf.getvalue())
    print(f'\n(gravado em {SAIDA})')


if __name__ == '__main__':
    main()
