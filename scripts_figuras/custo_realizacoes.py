"""
custo_realizacoes.py — quanto custa uma realização do experimento do limiar, medido nas realizações já gravadas.

    python custo_realizacoes.py

Não simula nada: lê os desfechos, os passos e os tempos gravados e leva poucos segundos. Dá os números das Seções 3.2 e 3.4.1 e
do Apêndice E:

1. Quando as realizações se decidem, na varredura fina (L = 51 a 401, teto de 3000 passos) e em L = 3201 (teto de 24 000): quantas
   ancoram, alcançam a borda ou ficam indecisas, com a mediana e o percentil 90 do passo da decisão.
2. As horas de processador de L = 3201 com o cálculo na janela (teste5.py, Parte D), por desfecho, e por ciclos locais (Testes 6 e 7).
3. O ganho de dinamica_local.py, que refaz só as decisões em torno dos sítios que mudaram e decide por ciclos locais, sobre o cálculo na
   janela. A comparação só usa realizações feitas duas vezes no mesmo computador. A Parte D do Teste 5 foi dividida entre dois: o
   principal subiu a partir da semente 0, e o segundo, um Ryzen 9 9950X, desceu a partir da 399 (teste5_maquina2.py). Eles se encontraram
   na semente 221, e as de 222 a 399 são só do segundo, em que o Teste 6 rodou inteiro. O programa confere essa divisão pelos tempos: uma
   realização que para antes de 200 passos gasta quase todo o tempo com o substrato, e esse tempo muda de um computador para o outro.
   Na janela, o teto era de 24 000 passos; por ciclos locais, de 100 000.

O tempo de uma realização é o de um processo, com os outros rodando ao mesmo tempo; as horas são a soma desses tempos.
Grava o que imprime em resultados_verificacao/custo_realizacoes.txt. Escrito com o Claude Opus 5.6.
"""
import collections
import glob
import io
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
FINA = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')
T5 = os.path.join(AQUI, 'teste5_moore1_eps1e-05_n09', 'resultados.jsonl')
T6 = os.path.join(AQUI, 'teste6_moore1_eps1e-05_n09', 'resultados.jsonl')
T7 = os.path.join(AQUI, 'teste7_moore1_eps1e-05_n09', 'resultados.jsonl')
SAIDA = os.path.join(AQUI, 'resultados_verificacao', 'custo_realizacoes.txt')
NOMES = {0: 'ancoram', 1: 'alcançam a borda', 2: 'indecisas no teto'}
S_SEGUNDA = 222                              # daqui a 399, só o segundo computador
buf = io.StringIO()


def out(s=''):
    print(s)
    buf.write(s + '\n')


def virg(x, casas=1):
    return f'{x:.{casas}f}'.replace('.', ',')


def linhas(arq, n):
    if not os.path.exists(arq):
        sys.exit(f'[ERRO] falta {os.path.relpath(arq, AQUI)}')
    R = [json.loads(l) for l in open(arq, encoding='utf-8') if l.strip()]
    if len(R) != n:
        sys.exit(f'[ERRO] {os.path.relpath(arq, AQUI)} tem {len(R)} realizações, e não {n}')
    return R


def quando(titulo, alc, t):
    out(f'\n{titulo}: {len(alc)} realizações')
    out('  desfecho                n   fração   passo da decisão: mediana   percentil 90')
    for c, nome in NOMES.items():
        m = alc == c
        if m.any():
            out(f'  {nome:18s} {m.sum():6d}   {virg(m.mean(), 3)}   {np.median(t[m]):25.0f}   {np.percentile(t[m], 90):12.0f}')
    out(f'  todas: mediana {np.median(t):.0f}, percentil 90 {np.percentile(t, 90):.0f}; decididas em até 250 passos: '
        f'{virg(100 * np.mean((t <= 250) & (alc != 2)))}%')


def main():
    alc, t = [], []
    for arq in sorted(glob.glob(os.path.join(FINA, 'resultados_b*.json'))):
        for k, v in json.load(open(arq, encoding='utf-8')).items():
            if not k.startswith('_'):
                alc += v['alc']
                t += v['t']
    if len(alc) != 156800:
        sys.exit(f'[ERRO] a varredura fina tem {len(alc)} realizações, e não 156800')
    D = [r for r in linhas(T5, 28078) if r['parte'] == 'D']
    Q = [r for r in linhas(T6, 18176) if r['L'] == 3201]
    chave = lambda r: (r['b'], r['p'], r['s'])
    janela, locais = {chave(r): r for r in D}, {chave(r): r for r in Q}
    if set(janela) != set(locais) or len(janela) != 13600:
        sys.exit('[ERRO] as realizações de L = 3201 dos Testes 5 e 6 não são as mesmas 13 600')

    out('1. QUANDO AS REALIZAÇÕES SE DECIDEM')
    quando('Varredura fina, L = 51 a 401, teto de 3000 passos', np.array(alc), np.array(t))
    quando('L = 3201, seis valores de b, teto de 24 000 passos', np.array([r['alc'] for r in D]), np.array([r['t'] for r in D]))

    out('\n2. AS HORAS DE PROCESSADOR DE L = 3201 NA JANELA (Teste 5, Parte D, nos dois computadores)')
    h = collections.defaultdict(float)
    for r in D:
        h[r['alc']] += r['seg'] / 3600
    out('  ' + '; '.join(f'{nome}: {virg(h[c])} h' for c, nome in NOMES.items()) + f'; todas: {virg(sum(h.values()))} h')
    out(f"  a mais longa: {virg(max(r['seg'] for r in D) / 3600, 2)} h")
    out(f"  as mesmas 13 600 por ciclos locais, com teto de 100 000 passos: {virg(sum(r['seg'] for r in Q) / 3600)} h")
    out(f"  as 7200 do Teste 7, com sementes novas, no mesmo teto: {virg(sum(r['seg'] for r in linhas(T7, 7200)) / 3600)} h")

    out('\n3. O GANHO, NAS REALIZAÇÕES DE L = 3201 FEITAS DUAS VEZES NO MESMO COMPUTADOR')
    curtas = [r for r in D if r['t'] < 200]
    um = [r['seg'] for r in curtas if r['s'] < 199]
    dois = [r['seg'] for r in curtas if r['s'] >= S_SEGUNDA]
    out(f'  divisão conferida pelos tempos das que param antes de 200 passos: sementes 0 a 198, de {virg(min(um))} a {virg(max(um))} s; '
        f'{S_SEGUNDA} a 399, de {virg(min(dois))} a {virg(max(dois))} s')
    if max(dois) >= min(um):
        sys.exit('[ERRO] os tempos não separam os dois computadores')
    K = [q for q in janela if q[2] >= S_SEGUNDA]
    out(f'  realizações com as sementes de {S_SEGUNDA} a 399: {len(K)}')
    if any(janela[q]['alc'] == 1 and (locais[q]['alc'], locais[q]['t']) != (1, janela[q]['t']) for q in K):
        sys.exit('[ERRO] uma realização que alcança a borda na janela saiu diferente por ciclos locais')
    out('  b       realizações   janela (h)   ciclos locais (h)   razão   mediana das que alcançam: janela (s)   ciclos locais (s)')
    for b in sorted({q[0] for q in K}) + [None]:
        kk = [q for q in K if b in (None, q[0])]
        a, c = (sum(X[q]['seg'] for q in kk) / 3600 for X in (janela, locais))
        ka = [q for q in kk if janela[q]['alc'] == 1]       # as mesmas decisões, no mesmo passo, nos dois programas
        ma, mc = (np.median([X[q]['seg'] for q in ka]) for X in (janela, locais))
        out(f"  {'todos' if b is None else virg(b, 3):6s} {len(kk):11d}   {virg(a):>10s}   {virg(c):>17s}   {virg(a / c):>5s}   "
            f'{ma:35.0f}   {virg(mc):>17s}')
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    open(SAIDA, 'w', encoding='utf-8').write(buf.getvalue())
    print('\n[gravado] resultados_verificacao/custo_realizacoes.txt')


if __name__ == '__main__':
    main()
