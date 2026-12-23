"""
queima_incerteza.py — incerteza dos expoentes da queima no limiar de percolação (validação da
Tabela II do artigo; Seção 2.7.2 e Ap. A.10 da dissertação; Fig. 2.30).

    python queima_incerteza.py            # as 6000 redes (o mesmo tempo de fig_2_30 sem cache)
    python queima_incerteza.py --teste    # 60 redes, só para conferir que roda (~1 min)

Refaz EXATAMENTE as 6000 realizações de fig_2_30_espalhamento_queima.py (mesmo gerador,
default_rng(23), mesma ordem de sorteio, mesmo código da queima), mas guarda a contribuição de
cada realização, em vez de só as somas. Confere que as somas coincidem, posição por posição, com
dados_espalhamento_queima.json (o cache da Fig. 2.30): se coincidirem, os ajustes publicados
(0,565; 0,084; 1,747) saem destes mesmos dados. Depois reamostra as realizações (bootstrap,
1000 reamostragens, default_rng(11)) e refaz os três ajustes em 20 <= t <= 200 e a média do
expoente efetivo em t >= 20, dando o desvio-padrão e o intervalo de 68 % de cada um.

Não altera nenhum arquivo existente. Grava:
    queima_incerteza_dados.npz                           (contribuições por realização)
    resultados_verificacao/queima_incerteza.txt          (o que for impresso)
"""
import io
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

AQUI = os.path.dirname(os.path.abspath(__file__))
TESTE = '--teste' in sys.argv
MOORE = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
PARAM = dict(L=801, tmax=200, n=6000, semente=23, pc=0.592746)    # os de fig_2_30
N_RODAR = 60 if TESTE else PARAM['n']
DMIN = 1.1307
ETA = (91 / 48) / DMIN - 1 - (5 / 48) / DMIN
DELTA = (5 / 48) / DMIN
DOIS_Z = 2 / DMIN
N_BOOT = 1000
CACHE = os.path.join(AQUI, 'dados_espalhamento_queima.json')
DADOS = os.path.join(AQUI, 'queima_incerteza_dados' + ('_teste' if TESTE else '') + '.npz')
SAIDA = os.path.join(AQUI, 'resultados_verificacao',
                     'queima_incerteza' + ('_teste' if TESTE else '') + '.txt')
buf = io.StringIO()


def out(s=''):
    print(s, flush=True)
    buf.write(s + '\n')


def simular(n):
    """O laço de dados() de fig_2_30, com as contribuições guardadas por realização."""
    L, T, c = PARAM['L'], PARAM['tmax'], PARAM['L'] // 2
    rng = np.random.default_rng(PARAM['semente'])
    rr, cc = np.indices((L, L))
    R2 = (rr - c) ** 2.0 + (cc - c) ** 2.0
    t_vida = np.zeros(n, np.int32)                 # a realização está viva em t <= t_vida
    nsh = np.zeros((n, T + 1), np.int32)
    r2s = np.zeros((n, T + 1), np.float64)
    t0 = time.time()
    for i in range(n):
        occ = rng.random((L, L)) >= PARAM['pc']
        occ[c, c] = True
        lab, _ = label(occ, structure=np.ones((3, 3)))
        cl = lab == lab[c, c]
        ys, xs = np.where(cl)
        if len(ys) == 1:
            nsh[i, 0] = 1
            t_vida[i] = 0
            continue
        idx = -np.ones((L, L), int)
        idx[ys, xs] = np.arange(len(ys))
        lin, col = [], []
        for dr, dc in MOORE:
            y2, x2 = ys + dr, xs + dc
            ok = (y2 >= 0) & (y2 < L) & (x2 >= 0) & (x2 < L)
            ok[ok] = cl[y2[ok], x2[ok]]
            lin.append(idx[ys[ok], xs[ok]])
            col.append(idx[y2[ok], x2[ok]])
        A = coo_matrix((np.ones(sum(map(len, lin))), (np.concatenate(lin), np.concatenate(col))),
                       shape=(len(ys),) * 2).tocsr()
        dist = shortest_path(A, unweighted=True, indices=idx[c, c], directed=False)
        fin = np.isfinite(dist)
        dd = dist[fin].astype(int)
        r2 = R2[ys, xs][fin]
        m = dd <= T
        np.add.at(nsh[i], dd[m], 1)
        np.add.at(r2s[i], dd[m], r2[m])
        t_vida[i] = min(int(dd.max()), T)
        if (i + 1) % 500 == 0:
            print(f'  {i + 1}/{n} redes ({(time.time() - t0) / 60:.1f} min)', flush=True)
    return t_vida, nsh, r2s


def somas(t_vida, nsh, r2s, pesos=None):
    """Somas sobre realizações (pesos = multiplicidade no bootstrap), como no cache."""
    T = nsh.shape[1] - 1
    w = np.ones(len(t_vida)) if pesos is None else pesos
    viva = np.zeros(T + 1)
    np.add.at(viva, t_vida, w)                    # quantas morrem exatamente em t_vida...
    viva = viva[::-1].cumsum()[::-1]              # ... e as vivas em t são as com t_vida >= t
    return viva, w @ nsh, w @ r2s


def ajustes(viva, nsh, r2s, n):
    t = np.arange(len(viva))
    N = nsh / n
    Ps = viva / n
    R2 = np.where(nsh > 0, r2s / np.maximum(nsh, 1), np.nan)
    m = (t >= 20) & (t <= 200)
    aj = lambda y: np.polyfit(np.log(t[m]), np.log(y[m]), 1)[0]
    tl = np.unique(np.round(np.geomspace(2, PARAM['tmax'], 22)).astype(int))
    alfa = np.diff(np.log(R2[tl])) / np.diff(np.log(tl))
    t_alfa = np.sqrt(tl[1:] * tl[:-1])
    return aj(N), -aj(Ps), aj(R2), alfa[t_alfa >= 20].mean()


def main():
    out('INCERTEZA DOS EXPOENTES DA QUEIMA (Moore, p = p_c, L = 801, t <= 200)')
    out(f'realizações: {N_RODAR}' + ('  [--teste]' if TESTE else ''))
    t0 = time.time()
    t_vida, nsh, r2s = simular(N_RODAR)
    np.savez_compressed(DADOS, t_vida=t_vida, nsh=nsh, r2s=r2s, parametros=json.dumps(PARAM))
    out(f'simulação: {(time.time() - t0) / 60:.1f} min; contribuições gravadas em {os.path.basename(DADOS)}')
    viva, ns, rs = somas(t_vida, nsh, r2s)
    if not TESTE and os.path.exists(CACHE):
        c = json.load(open(CACHE))
        iguais = (c.get('_parametros') == PARAM and np.array_equal(np.array(c['viva']), viva)
                  and np.array_equal(np.array(c['nsh']), ns) and np.array_equal(np.array(c['r2s']), rs))
        out('conferência com dados_espalhamento_queima.json (cache da Fig. 2.30): ' +
            ('as três somas são IGUAIS, posição por posição' if iguais else
             'DIFERENTES: mande esta saída (os dados não são os da figura)'))
    n = N_RODAR
    eta, delta, dz, aef = ajustes(viva, ns, rs, n)
    rng = np.random.default_rng(11)
    B = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        B.append(ajustes(*somas(t_vida, nsh, r2s, w), n))
    B = np.array(B)
    out('')
    out(f"{'grandeza':<34} {'medido':>8} {'desvio':>8} {'68 %':>17} {'teoria':>8} {'(med-teo)/desvio':>17}")
    nomes = ['eta (massa por camada, N ~ t^eta)', 'delta (sobrevivência, P ~ t^-delta)',
             'expoente de R^2 (2/d_min)', 'média do expoente efetivo, t>=20']
    teoria = [ETA, DELTA, DOIS_Z, DOIS_Z]
    for k, (nome, v, te) in enumerate(zip(nomes, (eta, delta, dz, aef), teoria)):
        sd = B[:, k].std(ddof=1)
        lo, hi = np.percentile(B[:, k], [16, 84])
        out(f'{nome:<34} {v:8.3f} {sd:8.3f}   [{lo:6.3f}, {hi:6.3f}] {te:8.3f} {(v - te) / sd:17.1f}')
    out('')
    out('Leitura: (med-teo)/desvio mede se a diferença para a teoria cabe na flutuação estatística.')
    out('Se não couber, a diferença é sistemática (correções de escala em t <= 200), não ruído.')
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    open(SAIDA, 'w', encoding='utf-8').write(buf.getvalue())
    print(f'\n(gravado em {SAIDA})')


if __name__ == '__main__':
    main()
