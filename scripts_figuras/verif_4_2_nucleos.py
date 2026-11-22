"""
Seção 4.2, parágrafo "O destino se decide nos primeiros passos" — conferência dos números.

    python verif_4_2_nucleos.py

Simula, com nucleo_numpy.py (a mesma dinâmica de engine_exemplos.py e da Figura 4.2), os
primeiros passos das 30 sementes da validação com b = 1,65 (dados/resumo_validacao.csv):
rede 100 x 100 sem buracos, metade de desertores sorteada como em engine_exemplos.aleatoria,
epsilon = 1e-4, sem mutação. Leva cerca de 10 s e não depende do Numba.

O que confere
-------------
  (1) quantos cooperadores restam em t = 1, dos 5000 iniciais (mínimo e máximo nas 30 sementes);
  (2) nas sementes em que a cooperação foi extinta (rho = 0 no CSV), o instante em que o
      último cooperador desaparece;
  (3) nas sementes que coexistem (rho >= 0,01 no CSV; o caminhante, com rho = 0,001, fica de
      fora), em quantas TODOS os cooperadores restantes em t = 2 ou t = 3 formam um único
      núcleo igual, a menos de translação, rotação e reflexão, a um retângulo 2 x 3 ou a um
      quadrado 3 x 3 isolados, ou a um estado da evolução de um deles. A evolução isolada dos
      dois núcleos (t = 0 a 5) é simulada aqui mesmo, numa rede 60 x 60 de desertores, e é
      essa a lista de formas aceitas.

Saída: imprime e grava resultados_verificacao/verif_4_2_nucleos.txt.
"""
import os
import sys

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from nucleo_numpy import passo_racional

B, EPS, L = 1.65, 1e-4, 100
C, D = 0, 1
SAIDA = os.path.join(AQUI, 'resultados_verificacao')
linhas = []


def out(s=''):
    print(s)
    linhas.append(s)


def passo(g):
    return passo_racional(g, 1.0, 0.0, B, EPS)[0]


def condicao_inicial(semente):
    """Idêntica a engine_exemplos.aleatoria: todos C, metade sorteada vira D."""
    np.random.seed(semente)
    g = np.zeros((L, L), np.int32)
    g.flat[np.random.choice(L * L, int(round(L * L * 0.5)), replace=False)] = D
    return g


def forma_canonica(celulas, Lr):
    """Representante da forma a menos de translação (no toro), rotação e reflexão."""
    cel = np.array(celulas)
    r0, c0 = cel[0]
    rel = np.array([((r - r0 + Lr // 2) % Lr - Lr // 2, (c - c0 + Lr // 2) % Lr - Lr // 2)
                    for r, c in cel])
    formas = []
    for k in range(4):
        for refletir in (False, True):
            x = rel.copy()
            if refletir:
                x[:, 1] = -x[:, 1]
            for _ in range(k):
                x = np.stack([x[:, 1], -x[:, 0]], 1)
            x = x - x.min(0)
            formas.append(tuple(sorted(map(tuple, x))))
    return min(formas)


def evolucao_isolada():
    L0 = 60
    aceitas = {}
    for nome, (h, w) in {'retângulo 2x3': (2, 3), 'quadrado 3x3': (3, 3)}.items():
        g = np.ones((L0, L0), np.int32)
        g[30:30 + h, 30:30 + w] = C
        tamanhos = []
        for t in range(6):
            cel = list(zip(*np.where(g == C)))
            if not cel:
                break
            aceitas.setdefault(forma_canonica(cel, L0), (nome, t))
            tamanhos.append(len(cel))
            g = passo(g)
        out(f'  evolução isolada do {nome}: número de cooperadores em t = 0..{len(tamanhos) - 1}: {tamanhos}')
    return aceitas


def main():
    csv = os.path.join(AQUI, 'dados', 'resumo_validacao.csv')
    d = pd.read_csv(csv, sep=';')
    s = d[np.isclose(d.b, B)]
    out('=' * 92)
    out(f'SEÇÃO 4.2 — primeiros passos das {len(s)} sementes da validação com b = {B} (L = {L})')
    out('=' * 92)
    aceitas = evolucao_isolada()

    n_t1, extintas, coexistem, achados = [], [], [], []
    for sem, rho in zip(s.semente.astype(int), s.rho_medio):
        g = condicao_inicial(sem)
        nc = [int((g == C).sum())]
        estados = [g]
        for _ in range(6):
            g = passo(g)
            estados.append(g)
            nc.append(int((g == C).sum()))
        n_t1.append(nc[1])
        if rho == 0:
            t_zero = next((t for t, v in enumerate(nc) if v == 0), None)
            extintas.append((sem, t_zero, nc[:4]))
        elif rho >= 0.01:
            coexistem.append(sem)
            for t in (2, 3):
                cel = list(zip(*np.where(estados[t] == C)))
                if cel and len(cel) <= 100:
                    f = forma_canonica(cel, L)
                    if f in aceitas:
                        achados.append((sem, t, len(cel), aceitas[f]))
                        break

    out('')
    out(f'(1) cooperadores em t = 1: de {min(n_t1)} a {max(n_t1)} (dos {L * L // 2} iniciais)')
    out(f'(2) sementes extintas: {len(extintas)}')
    for sem, tz, seq in extintas:
        out(f'      semente {sem}: zera em t = {tz}  (cooperadores em t = 0..3: {seq})')
    out(f'(3) sementes que coexistem: {len(coexistem)}; com um único núcleo de 6 ou 9 (ou estado da '
        f'evolução de um deles) em t = 2 ou 3: {len(achados)}')
    for sem, t, n, (nome, te) in achados:
        out(f'      semente {sem}: em t = {t}, {n} cooperadores = {nome} após {te} passo(s) isolado(s)')
    out('=' * 92)

    os.makedirs(SAIDA, exist_ok=True)
    with open(os.path.join(SAIDA, 'verif_4_2_nucleos.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f'\n  -> {os.path.join(SAIDA, "verif_4_2_nucleos.txt")}')


if __name__ == '__main__':
    main()
