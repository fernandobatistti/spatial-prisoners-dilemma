"""
Seção 5.2.2: de que lado da fronteira caem os buracos, em cada tipo de decisão.

    python buracos_fronteira.py          # alguns minutos; só imprime

Refaz realizações do catálogo (mesma inicialização de mecanismo_fronteira.uma_rodada) e, em cada
passo, para cada sítio da zona de fronteira (vizinhança fechada com cooperador e desertor),
identifica o melhor cooperador e o melhor desertor que ele vê (os de maior número de vizinhos
cooperadores; havendo empate, a média sobre os empatados) e conta os buracos na vizinhança de
cada um. Classifica o sítio pelo que acontece no passo: desertor que passa a cooperar, desertor que
permanece desertor, cooperador que passa a desertar ou cooperador que permanece cooperador. É uma associação medida, não uma relação de causa.
"""
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import busca_canal_retirada as B   # noqa: E402

MF, M_ = B.MF, B.M_
CASOS = [(1.07, 0.38), (1.45, 0.24), (1.633, 0.18)]
N_SEMENTES = 20


def medir(b, p, n=N_SEMENTES, L=101):
    dirs = M_.gerar_vizinhanca('moore', 1)
    C, D = M_.INDICE_C, M_.INDICE_D
    res = {'desertor que passa a cooperar': [], 'cooperador que passa a desertar': [], 'desertor que permanece desertor': [], 'cooperador que permanece cooperador': []}
    for s in range(n):
        est, ativo = B.trajetoria(L, p, b, MF.SEMENTE_BASE + s, dirs)
        h = (~ativo).astype(np.int16)
        hb = sum(np.roll(np.roll(h, int(d[0]), 0), int(d[1]), 1) for d in dirs)
        for t in range(len(est) - 1):
            g0, g1 = est[t], est[t + 1]
            nc = B.ncoop(g0, ativo, dirs)
            K, Mm, _, _ = MF.campos_KM(g0, ativo, dirs)
            for r, c in np.argwhere((K >= 0) & (Mm > 0) & ativo):
                viz = [(r, c)] + B.vizinhos(r, c, L, dirs)
                js = [v for v in viz if g0[v] == C and nc[v] == K[r, c]]
                ls = [v for v in viz if g0[v] == D and nc[v] == Mm[r, c]]
                if not js or not ls:
                    continue
                hj, hl = np.mean([hb[v] for v in js]), np.mean([hb[v] for v in ls])
                if g0[r, c] == D:
                    tipo = 'desertor que passa a cooperar' if g1[r, c] == C else 'desertor que permanece desertor'
                else:
                    tipo = 'cooperador que passa a desertar' if g1[r, c] == D else 'cooperador que permanece cooperador'
                res[tipo].append((hj, hl))
    return res


if __name__ == '__main__':
    for b, p in CASOS:
        res = medir(b, p)
        print(f'b = {b}, p = {p}, {N_SEMENTES} sementes:')
        for k, v in res.items():
            v = np.array(v)
            print(f'   {k:38s} n = {len(v):8d}   buracos junto ao melhor C: {v[:, 0].mean():.2f}   '
                  f'junto ao melhor D: {v[:, 1].mean():.2f}   mais buracos do lado do D: {100 * np.mean(v[:, 1] > v[:, 0]):.0f}%',
                  flush=True)
