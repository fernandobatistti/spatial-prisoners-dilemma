"""
Capítulo 4, parágrafo "Períodos observados" — períodos dos atratores com condição inicial
aleatória, medidos com um detector SEM limite de período.

    python periodos_atratores.py             # as 30 sementes da validação, em cada b (L = 100)
    python periodos_atratores.py --rede61    # acrescenta o teste avulso: L = 61 e 100,
                                             # b = 1,15 e 1,24, sementes 1 a 20
    python periodos_atratores.py --teste     # 3 sementes por b, para conferir que roda

Coloque na mesma pasta de engine_v2.py (precisa do Numba). Tempo estimado: 5 a 20 minutos
(as sementes que não entram em ciclo rodam até T_MAX; isso acontece sobretudo em
8/5 < b < 5/3, onde a coexistência é dinâmica).

Protocolo
---------
Mesma condição inicial da validação (Seção 4.2 e engine_exemplos.aleatoria): rede L x L sem
buracos, todos cooperadores, metade sorteada vira desertor (np.random.seed(semente)),
epsilon = 1e-4, imitar o melhor, síncrono, Moore, sem mutação. A cada passo guarda-se uma
assinatura BLAKE2b de 128 bits do estado num dicionário {assinatura: primeiro passo em que
apareceu}; quando um estado se repete, o período é a diferença entre os dois passos e o
transiente é o primeiro deles. Não há limite de período: só o limite de tempo T_MAX.

Para as sementes da validação, compara-se também com a coluna periodo_final de
dados/resumo_validacao.csv, obtida por resumo_validacao.py a partir da série de rho com
período máximo 64. O período de rho divide o período do estado; o script conta em quantas
sementes isso se verifica e quantas o CSV deixou sem período (nan).

Saída: imprime e grava resultados_verificacao/periodos_atratores.txt e, por semente,
resultados_verificacao/periodos_atratores.json.
"""
import hashlib
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import engine_v2 as motor

EPS = 1e-4
T_MAX = 20000
TESTE = '--teste' in sys.argv
REDE61 = '--rede61' in sys.argv
SAIDA = os.path.join(AQUI, 'resultados_verificacao')
linhas = []


def out(s=''):
    print(s, flush=True)
    linhas.append(s)


def condicao_inicial(semente, L):
    np.random.seed(semente)
    g = np.zeros((L, L), np.int32)
    g.flat[np.random.choice(L * L, int(round(L * L * 0.5)), replace=False)] = motor.INDICE_D
    return g


def periodo(semente, L, b, dirs):
    g = condicao_inicial(semente, L)
    PM = np.array([[1.0, 0.0], [b, EPS]], dtype=np.float64)
    di = np.zeros((1, 1), np.int32)
    du = np.zeros((1, 1))
    vistos = {hashlib.blake2b(g.astype(np.int8).tobytes(), digest_size=16).digest(): 0}
    for t in range(1, T_MAX + 1):
        _, _, pay = motor.censo_e_payoff_numba(g, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], dirs)
        g = motor.escolha_racional_numba(g, pay, L, 0.0, 0.0, dirs, di, du)
        h = hashlib.blake2b(g.astype(np.int8).tobytes(), digest_size=16).digest()
        if h in vistos:
            return t - vistos[h], vistos[h], int((g == motor.INDICE_C).sum())
        vistos[h] = t
    return None, None, int((g == motor.INDICE_C).sum())


def resumir(nome, regs):
    per = [r['periodo'] for r in regs if r['periodo'] is not None]
    sem = len(regs) - len(per)
    cont = Counter(per)
    dist = ', '.join(f'{k} ({v}x)' if v > 1 else f'{k}' for k, v in sorted(cont.items()))
    moda = max(cont.items(), key=lambda kv: (kv[1], -kv[0]))[0] if cont else None
    tr = [r['transiente'] for r in regs if r['transiente'] is not None]
    out(f'  {nome}: {len(regs)} sementes | períodos: {dist if dist else "--"}')
    out(f'  {"":{len(nome)}}  mais frequente: {moda} | maior: {max(per) if per else "--"} | '
        f'sem ciclo até T_MAX = {T_MAX}: {sem} | transiente mediano {np.median(tr) if tr else float("nan"):.0f} '
        f'(máximo {max(tr) if tr else "--"})')


def main():
    dirs = motor.gerar_vizinhanca('moore', 1)
    csv = pd.read_csv(os.path.join(AQUI, 'dados', 'resumo_validacao.csv'), sep=';')
    tudo = {}
    out('=' * 100)
    out(f'PERÍODOS DOS ATRATORES — condição inicial aleatória, detector por assinatura sem limite de período '
        f'(T_MAX = {T_MAX})')
    out('=' * 100)
    out('(1) as sementes da validação (dados/resumo_validacao.csv), L = 100')
    t0 = time.time()
    for b in sorted(csv.b.unique()):
        s = csv[np.isclose(csv.b, b)]
        if TESTE:
            s = s.head(3)
        regs = []
        for sem, p_csv in zip(s.semente.astype(int), s.periodo_final):
            per, tr, nc = periodo(sem, 100, float(b), dirs)
            regs.append(dict(semente=int(sem), periodo=per, transiente=tr, n_coop_final=nc,
                             periodo_rho_csv=None if np.isnan(p_csv) else int(p_csv)))
        tudo[f'validacao_b{b:.3f}'] = regs
        resumir(f'b = {b:.3f}', regs)
        comp = [r for r in regs if r['periodo'] is not None and r['periodo_rho_csv'] is not None]
        div = sum(r['periodo'] % r['periodo_rho_csv'] == 0 for r in comp)
        nan_csv = sum(r['periodo_rho_csv'] is None for r in regs)
        out(f'  {"":11}  CSV (rho, máx. 64): período de rho divide o do estado em {div}/{len(comp)}; '
            f'sem período no CSV: {nan_csv}   ({time.time() - t0:.0f} s)')

    if REDE61:
        out('')
        out('(2) teste avulso: L = 61 e 100, b = 1,15 e 1,24, sementes 1 a 20')
        sementes = range(1, 4) if TESTE else range(1, 21)
        for L in (61, 100):
            for b in (1.15, 1.24):
                regs = []
                for sem in sementes:
                    per, tr, nc = periodo(sem, L, b, dirs)
                    regs.append(dict(semente=sem, periodo=per, transiente=tr, n_coop_final=nc))
                tudo[f'avulso_L{L}_b{b:.2f}'] = regs
                resumir(f'L = {L}, b = {b:.2f}', regs)
    out('=' * 100)

    os.makedirs(SAIDA, exist_ok=True)
    sufixo = '_teste' if TESTE else ''
    with open(os.path.join(SAIDA, f'periodos_atratores{sufixo}.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')
    with open(os.path.join(SAIDA, f'periodos_atratores{sufixo}.json'), 'w') as f:
        json.dump(tudo, f)
    print(f'\n  -> {os.path.join(SAIDA, f"periodos_atratores{sufixo}.txt")}')


if __name__ == '__main__':
    main()
