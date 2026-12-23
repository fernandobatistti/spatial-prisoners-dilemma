"""Compara o Dilema do Prisioneiro estrito (P = eps = 1e-5, o usado na dissertação) com o fraco
(P = 0), com a mesma regra de imitar o melhor e o mesmo desempate por inércia.

Parte 1, um passo: em configurações aleatórias (cooperadores, desertores e buracos sorteados numa
rede pequena), calcula o passo seguinte com eps = 0 e com eps = 1e-5, com os núcleos de
engine_v2, e compara a rede inteira. Nos onze valores de b das varreduras, que ficam no interior dos
intervalos entre limiares k/m, as duas redes devem coincidir sempre. Controle: com b exatamente
sobre um limiar k/m, há empates k = b m que eps desfaz, e as redes devem diferir em parte dos casos;
isso mostra que a comparação detecta diferenças quando elas existem.

Parte 2, trajetórias: realizações completas do protocolo de invasão (colônia 9 x 9, L = 101, as
sementes 2000 a 2049 e a grade de p da varredura fina de cada b, teto de 3000 passos), com eps = 0
e eps = 1e-5 em paralelo, comparando a rede inteira a cada passo até a decisão.

Uso:  python verifica_eps0.py            (alguns minutos)
      python verifica_eps0.py --rapido   (menos casos, para conferir que roda)
Grava resultados_verificacao/verifica_eps0.json.
"""
import json
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import varredura_limiar_dinamico as V  # noqa: E402

motor = V.motor
BS = (1.07, 1.155, 1.183, 1.225, 1.24, 1.29, 1.367, 1.45, 1.55, 1.633, 1.70)
CONTROLE = (6 / 5, 5 / 4, 4 / 3, 7 / 5, 3 / 2, 8 / 5, 5 / 3)
EPS = 1e-5


def _passo(g, L, b, eps, d, di, du):
    _, _, pay = motor.censo_e_payoff_numba(g, L, 1.0, 0.0, b, eps, d)
    return motor.escolha_racional_numba(g, pay, L, 0.0, 0.0, d, di, du)


def parte1(n_por_b, semente=11):
    d = motor.gerar_vizinhanca('moore', 1)
    di = np.zeros((1, 1), np.int32)
    du = np.zeros((1, 1))
    rng = np.random.default_rng(semente)
    out = {}
    for grupo, valores in (('entre limiares', BS), ('sobre limiares (controle)', CONTROLE)):
        for b in valores:
            dif = 0
            for _ in range(n_por_b):
                L = int(rng.integers(9, 40))
                pr = rng.dirichlet([1, 1, 1])
                g = rng.choice(3, size=(L, L), p=pr).astype(np.int32)   # 0 = C, 1 = D, 2 = buraco
                a = _passo(g.copy(), L, b, 0.0, d, di, du)
                e = _passo(g.copy(), L, b, EPS, d, di, du)
                a[g == 2] = 2
                e[g == 2] = 2
                dif += not np.array_equal(a, e)
            out[f'{b:.6f}'] = dict(grupo=grupo, configuracoes=n_por_b, diferentes=dif)
    return out


def trajetorias(L, p, semente, b, d, di, du):
    """Roda eps = 0 e eps = 1e-5 em paralelo; devolve (iguais, passos, desfecho)."""
    V.configurar_motor(b)
    np.random.seed(semente)
    grid, paredes, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
    ativo, ell, ux, uy = motor.construir_substrato(grid, colonia, origem, L, d)
    comp = ell >= 0
    borda = comp & (np.maximum(np.abs(ux), np.abs(uy)) >= L // 2 - 1)
    inv = motor.ESTRATEGIA_INVASOR
    g0, g1 = grid.copy(), grid.copy()
    vistos = {V._hash(g1)}
    for t in range(1, V.T_MAX + 1):
        g0 = _passo(g0, L, b, 0.0, d, di, du)
        g1 = _passo(g1, L, b, EPS, d, di, du)
        g0[~ativo] = motor.INDICE_BURACO
        g1[~ativo] = motor.INDICE_BURACO
        if not np.array_equal(g0, g1):
            return False, t, 'diferem'
        X = (g1 == inv) & comp
        if (X & borda).any():
            return True, t, 'alcancou'
        if not X.any():
            return True, t, 'travou'
        h = V._hash(g1)
        if h in vistos:
            return True, t, 'travou'
        vistos.add(h)
    return True, V.T_MAX, 'indeciso'


def parte2(n_sementes, L=101, bs=BS):
    d = motor.gerar_vizinhanca('moore', 1)
    di = np.zeros((1, 1), np.int32)
    du = np.zeros((1, 1))
    out = {}
    for b in bs:
        ps = V.grade_p(b)
        n = iguais = passos = 0
        desf = {'alcancou': 0, 'travou': 0, 'indeciso': 0, 'diferem': 0}
        for p in ps:
            for s in range(n_sementes):
                ok, t, r = trajetorias(L, float(p), V.SEMENTE_BASE + s, b, d, di, du)
                n += 1
                iguais += ok
                passos += t
                desf[r] += 1
        out[f'{b:.6f}'] = dict(L=L, pontos_p=len(ps), realizacoes=n, iguais=iguais,
                                passos_comparados=passos, desfechos=desf)
        print(f'  b = {b:<6} {iguais} de {n} trajetórias iguais passo a passo '
              f'({passos} passos; alcance {desf["alcancou"]}, travou {desf["travou"]}, '
              f'indecisas {desf["indeciso"]})', flush=True)
    return out


def main():
    rapido = '--rapido' in sys.argv
    t0 = time.time()
    n1, n2 = (200, 5) if rapido else (2000, 50)
    print(f'Parte 1: um passo em configurações aleatórias, {n1} por valor de b', flush=True)
    r1 = parte1(n1)
    for b, r in r1.items():
        print(f'  b = {float(b):.4f} ({r["grupo"]}): {r["diferentes"]} de {r["configuracoes"]} diferentes',
              flush=True)
    print(f'Parte 2: trajetórias completas, L = 101, sementes 2000 a {1999 + n2}, grade da varredura fina',
          flush=True)
    r2 = parte2(n2)
    ok1 = all(r['diferentes'] == 0 for r in r1.values() if r['grupo'] == 'entre limiares')
    sens = sum(r['diferentes'] > 0 for r in r1.values() if r['grupo'] != 'entre limiares')
    ok2 = all(r['iguais'] == r['realizacoes'] for r in r2.values())
    print(f'Resumo: entre limiares, um passo {"sempre igual" if ok1 else "COM DIFERENÇAS"}; '
          f'trajetórias {"sempre iguais" if ok2 else "COM DIFERENÇAS"}; controle sobre limiares: '
          f'diferenças em {sens} de {len(CONTROLE)} valores. ({time.time() - t0:.0f} s)', flush=True)
    os.makedirs(os.path.join(AQUI, 'resultados_verificacao'), exist_ok=True)
    with open(os.path.join(AQUI, 'resultados_verificacao', 'verifica_eps0.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(eps=EPS, parte1=r1, parte2=r2, rapido=rapido), f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
