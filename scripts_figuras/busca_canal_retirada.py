"""
Procura, nas próprias realizações do catálogo (mecanismo_fronteira.py), a sequência da
hipótese da Seção 5.2.3 em b = 1,633 (8/5 < b < 5/3):

  passo t   : um cooperador i, com k̂_i = 8 e m̂_i = 5, recua (C -> D); o desertor l que lhe dá
              m̂_i = 5 tem i entre os seus cinco vizinhos cooperadores;
  passo t+1 : l continua desertor e passa a ter 4 vizinhos cooperadores (ganho 4b);
  passo t+2 : um desertor d, que em t via l como o melhor desertor (m̂_d = 5), passa a cooperar,
              agora com m̂_d = 4 e k̂_d >= 7 > 4b.

Não desenha nada: grava os casos encontrados em canal_retirada_casos.json, que
fig_5_05_decisao_local.py usa para refazer e desenhar a sequência.
"""
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import mecanismo_fronteira as MF   # noqa: E402

M_ = MF.motor


def trajetoria(L, p, b, semente, dirs, tmax=400):
    """estados sucessivos de uma realização do catálogo (mesma inicialização de uma_rodada)"""
    MF.configurar_motor(b)
    np.random.seed(semente)
    grid, _, colonia, origem = M_.inicializar_universo(L, p_buracos=p, p_coop=0.0)
    ativo, ell, ux, uy = M_.construir_substrato(grid, colonia, origem, L, dirs)
    PM = M_.matriz_payoff()
    di, du = np.zeros((1, 1), np.int32), np.zeros((1, 1))
    estados = [grid.copy()]
    for t in range(tmax):
        _, _, pay = M_.censo_e_payoff_numba(grid, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], dirs)
        novo = M_.escolha_racional_numba(grid, pay, L, 0.0, 0.0, dirs, di, du)
        novo[~ativo] = M_.INDICE_BURACO
        if np.array_equal(novo, grid):
            break
        grid = novo
        estados.append(grid.copy())
    return estados, ativo


def ncoop(grid, ativo, dirs):
    eh_c = ((grid == M_.INDICE_C) & ativo).astype(np.int16)
    return sum(np.roll(np.roll(eh_c, int(d[0]), 0), int(d[1]), 1) for d in dirs)


def vizinhos(r, c, L, dirs):
    return [((r + int(d[0])) % L, (c + int(d[1])) % L) for d in dirs]


def procurar(b=1.633, ps=(0.18, 0.22), L=101, n_sementes=300, max_casos=5):
    dirs = M_.gerar_vizinhanca('moore', 1)
    C, D = M_.INDICE_C, M_.INDICE_D
    casos = []
    for p in ps:
        for s in range(n_sementes):
            est, ativo = trajetoria(L, p, b, MF.SEMENTE_BASE + s, dirs)
            for t in range(len(est) - 2):
                g0, g1, g2 = est[t], est[t + 1], est[t + 2]
                K0, M0, _, _ = MF.campos_KM(g0, ativo, dirs)
                nc0, nc1 = ncoop(g0, ativo, dirs), ncoop(g1, ativo, dirs)
                K1, M1, _, _ = MF.campos_KM(g1, ativo, dirs)
                recuos = np.argwhere((g0 == C) & (g1 == D) & (K0 == 8) & (M0 == 5))
                for r, c in recuos:
                    for (lr, lc) in vizinhos(r, c, L, dirs):
                        if not (g0[lr, lc] == D and nc0[lr, lc] == 5 and g1[lr, lc] == D and nc1[lr, lc] == 4):
                            continue
                        # um desertor d que via l (5) em t e passa a cooperar em t+2 vendo 4 como o máximo
                        for (dr, dc) in [(lr, lc)] + vizinhos(lr, lc, L, dirs):
                            if (g0[dr, dc] == D and g1[dr, dc] == D and g2[dr, dc] == C
                                    and M0[dr, dc] == 5 and M1[dr, dc] == 4 and K1[dr, dc] >= 7):
                                casos.append(dict(b=b, p=p, L=L, semente=int(MF.SEMENTE_BASE + s), t=int(t),
                                                  i=[int(r), int(c)], l=[int(lr), int(lc)], d=[int(dr), int(dc)],
                                                  k_d=int(K1[dr, dc])))
                                print('  caso:', casos[-1], flush=True)
                                if len(casos) >= max_casos:
                                    return casos
    return casos


def estatisticas(b=1.633, p=0.18, L=101, n_sementes=25):
    """Conta, nas n primeiras sementes, os desertores com cinco alimentadores ao lado de um recuo
    8/5; quantos alimentadores restam no passo seguinte; quantas vezes a frente avança, dois
    passos depois, sobre um sítio da vizinhança desse desertor que era desertor; e quantos desses
    sítios continuam cooperadores no último estado da trajetória (até 400 passos)."""
    import collections
    dirs = M_.gerar_vizinhanca('moore', 1)
    C, D = M_.INDICE_C, M_.INDICE_D
    restam = collections.Counter(); n_ev = n_av = n_fica = 0
    for s in range(n_sementes):
        est, ativo = trajetoria(L, p, b, MF.SEMENTE_BASE + s, dirs)
        for t in range(len(est) - 2):
            g0, g1, g2 = est[t], est[t + 1], est[t + 2]
            K0, M0, _, _ = MF.campos_KM(g0, ativo, dirs)
            rec = np.argwhere((g0 == C) & (g1 == D) & (K0 == 8) & (M0 == 5))
            if len(rec) == 0:
                continue
            nc0, nc1 = ncoop(g0, ativo, dirs), ncoop(g1, ativo, dirs)
            vistos = set()
            for r, c in rec:
                for lr, lc in vizinhos(r, c, L, dirs):
                    if (lr, lc) in vistos or not (g0[lr, lc] == D and nc0[lr, lc] == 5 and g1[lr, lc] == D):
                        continue
                    vistos.add((lr, lc)); n_ev += 1; restam[int(nc1[lr, lc])] += 1
                    av = [(a, b_) for a, b_ in [(lr, lc)] + vizinhos(lr, lc, L, dirs)
                          if g0[a, b_] == D and g1[a, b_] == D and g2[a, b_] == C]
                    if av:
                        n_av += 1
                        n_fica += any(est[-1][a, b_] == C for a, b_ in av)
    print(f'  b = {b}, p = {p}, {n_sementes} sementes: {n_ev} desertores com cinco alimentadores ao lado de um recuo 8/5')
    print(f'  alimentadores que restam no passo seguinte: {dict(sorted(restam.items()))}')
    print(f'  avanço local dois passos depois: {n_av} ({100 * n_av / max(n_ev, 1):.1f}%); '
          f'continua cooperador no último estado: {n_fica} ({100 * n_fica / max(n_av, 1):.0f}% dos avanços)')


if __name__ == '__main__':
    estatisticas()
    casos = procurar()
    json.dump(casos, open(os.path.join(AQUI, 'canal_retirada_casos.json'), 'w'), indent=1)
    print(f'{len(casos)} casos encontrados')
