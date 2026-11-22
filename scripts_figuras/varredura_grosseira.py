"""
Varredura grosseira do limiar dinâmico (a que escolhe as janelas finas da Seção 5.1).

    python varredura_grosseira.py            # ~10 a 30 min em paralelo; retomável

Mesmo protocolo e mesma realização do Experimento A (varredura_limiar_dinamico.uma_rodada):
invasão determinística, mu = 0, colônia 9 x 9, epsilon = 1e-5, T_MAX = 3000, mesma
SEMENTE_BASE. Diferenças: um único tamanho, L = 101, 100 sementes por ponto, e uma grade larga
de p, de 0 a 0,60 com passo 0,02, em um b no interior de cada intervalo entre limiares k/m de
1 a 2 (11 valores). Saída: varredura_grosseira/varredura_grosseira.csv, uma linha por realização.

No fim, confere que os pontos que coincidem com a grade fina do Experimento A (mesmo b, p e
L = 101, sementes 0 a 99) deram exatamente o mesmo desfecho gravado lá.
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import csv
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import varredura_limiar_dinamico as V   # noqa: E402

B_GROSSO = [1.07, 1.155, 1.183, 1.225, 1.29, 1.367, 1.45, 1.55, 1.633, 1.708, 1.875]
P_GROSSO = [round(x, 4) for x in np.arange(0.0, 0.60 + 1e-9, 0.02)]
L, N = 101, 100
SAIDA = os.path.join(AQUI, 'varredura_grosseira')
ARQ = os.path.join(SAIDA, 'varredura_grosseira.csv')
_DIR = None


def realizacao(args):
    global _DIR
    b, p, s = args
    if _DIR is None:
        _DIR = V.motor.gerar_vizinhanca('moore', 1)
    V.configurar_motor(b)
    c, fr, t = V.uma_rodada(L, p, V.SEMENTE_BASE + s, _DIR)
    return b, p, s, c, fr, t


def main():
    os.makedirs(SAIDA, exist_ok=True)
    feitas = set()
    if os.path.exists(ARQ):
        with open(ARQ, encoding='utf-8') as f:
            for r in csv.DictReader(f, delimiter=';'):
                feitas.add((float(r['b']), float(r['p']), int(r['semente'])))
    tarefas = [(b, p, s) for b in B_GROSSO for p in P_GROSSO for s in range(N) if (b, p, s) not in feitas]
    print(f'{len(tarefas)} realizações a fazer (de {len(B_GROSSO) * len(P_GROSSO) * N})', flush=True)
    if tarefas:
        novo = not os.path.exists(ARQ)
        nproc = max(1, (os.cpu_count() or 2) - 1)
        t0 = time.time()
        with open(ARQ, 'a', newline='', encoding='utf-8') as f, \
                ProcessPoolExecutor(max_workers=nproc, mp_context=multiprocessing.get_context('spawn')) as ex:
            w = csv.writer(f, delimiter=';')
            if novo:
                w.writerow(['b', 'p', 'L', 'semente', 'codigo', 'frac', 't'])
            futs = [ex.submit(realizacao, a) for a in tarefas]
            for i, fu in enumerate(as_completed(futs), 1):
                b, p, s, c, fr, t = fu.result()
                w.writerow([b, f'{p:.4f}', L, s, c, fr, t])
                if i % 500 == 0 or i == len(tarefas):
                    f.flush()
                    dt = time.time() - t0
                    print(f'  {i}/{len(tarefas)}  {dt / 60:.1f} min; faltam ~{dt / i * (len(tarefas) - i) / 60:.0f} min',
                          flush=True)
    # conferência com o Experimento A, onde as grades coincidem
    import pandas as pd
    d = pd.read_csv(ARQ, sep=';')
    n_ok = n_tot = 0
    for b in B_GROSSO:
        if b not in V.P_POR_B:
            continue
        dados = V.carregar(b)
        for p in V.grade_p(b):
            ent = dados.get(f'L{L}_p{p:.4f}')
            if not ent:
                continue
            g = d[(d.b == b) & (abs(d.p - p) < 1e-9)].sort_values('semente')
            for s, c in zip(g.semente, g.codigo):
                if s < len(ent['alc']):
                    n_tot += 1
                    n_ok += int(ent['alc'][s] == c)
    print(f'  conferência com o Experimento A: {n_ok} de {n_tot} desfechos iguais'
          + ('' if n_ok == n_tot else '  <- HÁ DIFERENÇAS, me avise'))
    print('pronto. Saída:', ARQ)


if __name__ == '__main__':
    main()
