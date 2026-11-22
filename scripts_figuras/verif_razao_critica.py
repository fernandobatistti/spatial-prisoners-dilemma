"""
Seção 5.2.1 — conferência do critério da razão crítica contra o próprio motor.

    python verif_razao_critica.py

Coloque na mesma pasta de engine_v2.py e mecanismo_fronteira.py (precisa do Numba).
Leva cerca de um minuto.

O que confere
-------------
O catálogo da Seção 5.2 (mecanismo_fronteira.py) usa, para cada sítio i, os campos
k^_i (maior número de vizinhos cooperadores entre os cooperadores da vizinhança fechada de i,
-1 se não há cooperador) e m^_i (o mesmo entre os desertores, 0 se não há desertor),
calculados pela função mecanismo_fronteira.campos_KM, e o critério do Apêndice A,

    s_i(t+1) = C  <=>  b < k^_i / m^_i     (com m^_i = 0 lido como "nenhum desertor": fica C).

Este script aplica o critério a TODOS os sítios ativos, passo a passo, e compara com o estado
que o motor (engine_v2.censo_e_payoff_numba + escolha_racional_numba, imitar o melhor com
desempate por inércia, epsilon = 1e-5) de fato produz.

Amostra (fixada aqui, para o número ser reprodutível): L = 101, sementes 2000 a 2009 (os
substratos do Experimento A), 40 passos a partir da colônia 9 x 9, em três combinações (b, p),
uma por patamar do catálogo: (1,07; 0,38), (1,45; 0,24) e (1,633; 0,18).

Conta-se:
  sítios avaliados   todos os sítios ativos, em todos os passos;
  decisões           os da zona de fronteira (vizinhança fechada com C e D: k^ >= 0 e m^ > 0),
                     os únicos em que o critério não é trivial;
  mudanças           sítios que trocaram de estratégia no passo;
  discordâncias      sítios em que o critério e o motor divergem (esperado: zero).

Saída: imprime e grava resultados_verificacao/verif_razao_critica.txt.
"""
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import mecanismo_fronteira as MF            # importa engine_v2 como MF.motor
motor = MF.motor

L = 101
COMBINACOES = [(1.07, 0.38), (1.45, 0.24), (1.633, 0.18)]
SEMENTES = range(2000, 2010)
PASSOS = 40
SAIDA = os.path.join(AQUI, 'resultados_verificacao')
linhas = []


def out(s=''):
    print(s)
    linhas.append(s)


def main():
    dirs = motor.gerar_vizinhanca('moore', 1)
    di = np.zeros((1, 1), np.int32)
    du = np.zeros((1, 1))
    C = motor.INDICE_C
    out('=' * 96)
    out('SEÇÃO 5.2.1 — critério b < k^/m^ contra o motor (todos os sítios ativos, passo a passo)')
    out(f'L = {L}, sementes {SEMENTES.start}-{SEMENTES.stop - 1}, {PASSOS} passos, epsilon = {MF.EPSILON:g}')
    out('=' * 96)
    tot = {'sitios': 0, 'decisoes': 0, 'mudancas': 0, 'disc': 0, 'disc_zona': 0}
    for b, p in COMBINACOES:
        MF.configurar_motor(b)
        PM = motor.matriz_payoff()
        acc = dict.fromkeys(tot, 0)
        for s in SEMENTES:
            np.random.seed(s)
            grid, _, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
            ativo = grid != motor.INDICE_BURACO
            for _ in range(PASSOS):
                K, M, eh_c, eh_d = MF.campos_KM(grid, ativo, dirs)
                previsto_c = (K >= 0) & ((M == 0) | (K > b * M))
                _, _, pay = motor.censo_e_payoff_numba(grid, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], dirs)
                novo = motor.escolha_racional_numba(grid, pay, L, 0.0, 0.0, dirs, di, du)
                novo[~ativo] = motor.INDICE_BURACO
                real_c = novo == C
                zona = ativo & (K >= 0) & (M > 0)
                disc = ativo & (previsto_c != real_c)
                acc['sitios'] += int(ativo.sum())
                acc['decisoes'] += int(zona.sum())
                acc['mudancas'] += int((ativo & (novo != grid)).sum())
                acc['disc'] += int(disc.sum())
                acc['disc_zona'] += int((disc & zona).sum())
                grid = novo
        out(f'  b = {b:<6} p = {p:.2f}: sítios avaliados {acc["sitios"]:>9} | decisões {acc["decisoes"]:>7} | '
            f'mudanças {acc["mudancas"]:>6} | discordâncias {acc["disc"]} (na zona: {acc["disc_zona"]})')
        for k in tot:
            tot[k] += acc[k]
    out('-' * 96)
    out(f'  total: sítios avaliados {tot["sitios"]} | decisões {tot["decisoes"]} | mudanças {tot["mudancas"]} | '
        f'discordâncias {tot["disc"]}' + ('   OK' if tot['disc'] == 0 else '   VERIFICAR'))
    out('=' * 96)

    os.makedirs(SAIDA, exist_ok=True)
    with open(os.path.join(SAIDA, 'verif_razao_critica.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f'\n  -> {os.path.join(SAIDA, "verif_razao_critica.txt")}')


if __name__ == '__main__':
    main()
