"""
teste_sem_ajuste_1601.py — o teste sem ajuste do Apêndice A ("Um teste sem ajuste") aplicado aos
dois maiores tamanhos, L = 801 e 1601, em b = 1,07 e 1,29. Não simula nada; leva segundos.

    python teste_sem_ajuste_1601.py

Usa os MESMOS critérios de teste_sem_ajuste.py (importados dele, sem alteração), fixados antes de
qualquer dado de L = 1601: razão >= 0,95; sobreposição dos intervalos de Wilson (z = 1); queda
menor que 2 ou 1 desvio-padrão, sigma^2 = P1(1-P1)/n1 + P2(1-P2)/n2; e as duas convenções para os
indecisos (ancorados ou alcance). A única diferença é o par de tamanhos: aqui L = 801 e 1601, na
grade comum de passo 0,005 das rodadas de varredura_L801.py (Fase 1) e testes_estresse.py.

Lê:
  limiar_dinamico_L801_moore1_eps1e-05_n09/resultados_L801.jsonl   (L = 801, p = 0,34 a 0,38)
  testes_estresse_moore1_eps1e-05_n09/resultados.jsonl             (L = 1601; L = 801 nos p novos)
Grava resultados_verificacao/teste_sem_ajuste_1601.txt.
"""
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import teste_sem_ajuste as TSA      # noqa: E402  (só as funções; o main dele não roda)

ARQ_801 = os.path.join(AQUI, 'limiar_dinamico_L801_moore1_eps1e-05_n09', 'resultados_L801.jsonl')
ARQ_NOVO = os.path.join(AQUI, 'testes_estresse_moore1_eps1e-05_n09', 'resultados.jsonl')
SAIDA = os.path.join(AQUI, 'resultados_verificacao', 'teste_sem_ajuste_1601.txt')
N = 400
GRADE = {1.07: [0.350, 0.355, 0.360, 0.365, 0.370], 1.29: [0.340, 0.345, 0.350, 0.355, 0.360]}
linhas = []


def out(s=''):
    print(s)
    linhas.append(s)


def ler():
    alc = {}
    for arq, so_parte1 in ((ARQ_801, False), (ARQ_NOVO, True)):
        if not os.path.exists(arq):
            sys.exit(f'[ERRO] não achei {arq}')
        for l in open(arq, encoding='utf-8'):
            if not l.strip():
                continue
            r = json.loads(l)
            if so_parte1 and r.get('parte') != 1:
                continue
            k = (r['b'], r['L'], round(r['p'], 4))
            alc.setdefault(k, -np.ones(N, int))[r['s']] = r['alc']
    return alc


def main():
    alc = ler()
    out('TESTE SEM AJUSTE COM L = 801 E 1601 (mesmos critérios de teste_sem_ajuste.py)')
    for b, ps in GRADE.items():
        falta = [(L, p) for L in (801, 1601) for p in ps if (b, L, round(p, 4)) not in alc
                 or (alc[(b, L, round(p, 4))] < 0).any()]
        if falta:
            out(f'\nb = {b}: dados incompletos em {falta}; nada a fazer')
            continue
        for ia in (False, True):
            conv = 'indecisos como alcance' if ia else 'indecisos como ancoramento (convenção da Tabela 5.1)'
            out(f'\n--- b = {b} | {conv}')
            out(f"   {'p':>6} | {'P_alc(801)':>10} {'P_alc(1601)':>11} | {'queda':>7} {'sigma':>6} "
                f"{'queda/sigma':>11} | " + ' '.join(f'{n:>10}' for n in TSA.CRITERIOS))
            cl = {n: [] for n in TSA.CRITERIOS}
            for p in ps:
                a1 = TSA.alvo(alc[(b, 801, round(p, 4))], ia)
                a2 = TSA.alvo(alc[(b, 1601, round(p, 4))], ia)
                dif = a1.mean() - a2.mean()
                sg = TSA._sigma(a1, a2)
                marcas = []
                for n, crit in TSA.CRITERIOS.items():
                    s = (a1.sum() > 0) and bool(crit(a1, a2))
                    cl[n].append((p, 'S' if s else 'D'))
                    marcas.append('satura' if s else 'decai')
                z = dif / sg if sg > 0 else float('nan')
                out(f'   {p:6.3f} | {a1.mean():10.4f} {a2.mean():11.4f} | {dif:+7.4f} {sg:6.4f} {z:+11.2f} | '
                    + ' '.join(f'{m:>10}' for m in marcas))
            for n in TSA.CRITERIOS:
                us = pd_ = None
                for p, c in cl[n]:
                    if pd_ is None and c == 'S':
                        us = p
                    elif pd_ is None and c == 'D' and us is not None:
                        pd_ = p
                nm = pd_ is not None and any(c == 'S' and p > pd_ for p, c in cl[n])
                iv = f'{us:.3f} a {pd_:.3f}' if (us is not None and pd_ is not None) else 'sem intervalo'
                out(f'   {n:>12}: limiar entre {iv}' + ('   [não monotônico]' if nm else ''))
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    with open(SAIDA, 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f'\n(gravado em {SAIDA})')


if __name__ == '__main__':
    main()
