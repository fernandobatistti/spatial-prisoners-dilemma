"""
O experimento da frente (Seção 5.3) refeito com uma coluna a mais: a distância MÉDIA dos sítios da
colônia à origem, <r>, além da quadrática média <r^2> (R2_origem). Pedido do orientador para a
Seção 5.3.3. Em paralelo e retomável.

    python espalhamento_rmedio.py --conferir           # ~2 min: compara com o experimento gravado (b = 1,07)
    python espalhamento_rmedio.py                      # b = 1,07 (já feito na rodada 45)
    python espalhamento_rmedio.py --b 1.45             # segundo degrau
    python espalhamento_rmedio.py --b 1.55             # terceiro degrau

Para os dois degraus novos, os valores de p ficam nas mesmas posições relativas ao limiar
dinâmico que em b = 1,07 (0, cerca de 56%, 84%, 95%, 101% e 112% de p*_c).

Usa exatamente a realização de espalhamento_frente.py (mesmo motor, mesmas sementes, mesmos
valores de p, L, T_MAX e instantes de medida); a única mudança é gravar também 'r_medio'.
Saída: espalhamento_rmedio_b1.0700_moore1_n09/rmedio.jsonl (uma linha por realização).
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import json
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import espalhamento_frente as EF   # noqa: E402

# o valor de b vem da linha de comando (--b) e passa aos processos auxiliares pelo ambiente
if '--b' in sys.argv:
    os.environ['ESP_B'] = sys.argv[sys.argv.index('--b') + 1]
P_POR_B = {1.07: [0.00, 0.20, 0.30, 0.34, 0.36, 0.40],
           1.45: [0.00, 0.12, 0.18, 0.20, 0.21, 0.24],
           1.55: [0.00, 0.08, 0.11, 0.12, 0.13, 0.15]}
EF.B = float(os.environ.get('ESP_B', EF.B))
EF.P_VALS = P_POR_B[EF.B]

PASTA = os.path.join(AQUI, f'espalhamento_rmedio_b{EF.B:.4f}_moore1_n0{EF.LADO_COLONIA}')
ARQ = os.path.join(PASTA, 'rmedio.jsonl')
_orig = EF.motor.observaveis_colonia


def _obs_com_rmedio(colonia, ell, ux, uy, labels, tam, px, py, L):
    obs = _orig(colonia, ell, ux, uy, labels, tam, px, py, L)
    sel = colonia & (ell >= 0)
    obs['r_medio'] = float(np.sqrt(ux[sel].astype(np.float64) ** 2 + uy[sel].astype(np.float64) ** 2).mean()) \
        if sel.any() else float('nan')
    return obs


EF.motor.observaveis_colonia = _obs_com_rmedio
EF.CAMPOS = tuple(EF.CAMPOS) + ('r_medio',)
_DIR = None


def realizacao(args):
    global _DIR
    p, L, s = args
    if _DIR is None:
        EF.configurar_motor()
        _DIR = EF.motor.gerar_vizinhanca('moore', 1)
    buffers = (np.zeros((L, L), np.int32), np.zeros(L * L, np.int32), np.zeros(L * L, np.int32),
               np.zeros((L, L), np.int32), np.zeros((L, L), np.int32), np.zeros(L * L + 1, np.bool_),
               np.zeros(L * L + 1, np.bool_), np.zeros(L * L + 1, np.bool_))
    serie = EF.uma_rodada(L, p, EF.SEMENTE_BASE + s, _DIR, buffers)
    return dict(p=p, L=L, s=s, serie=serie)


def conferir():
    ok = True
    for p in (0.36,):
        arq = os.path.join(EF.PASTA, f'espalhamento_p{p:.4f}.json')
        if not os.path.exists(arq):
            print('  não achei os dados gravados do experimento da frente; pule a conferência'); return
        antigo = json.load(open(arq, encoding='utf-8'))['L201']['series']
        for s in range(2):
            r = realizacao((p, 201, s))['serie']
            igual = r['R2_origem'] == antigo[s]['R2_origem'] and r['N_col'] == antigo[s]['N_col']
            ok &= igual
            print(f'  p = {p}, L = 201, semente {s}: R2 e massa {"iguais" if igual else "DIFERENTES"}', flush=True)
    print('  conferência: ' + ('tudo igual' if ok else 'HÁ DIFERENÇAS (não rode o resto; me avise)'))


def main():
    feitas = set()
    if os.path.exists(ARQ):
        for l in open(ARQ, encoding='utf-8'):
            if l.strip():
                r = json.loads(l); feitas.add((r['p'], r['L'], r['s']))
    tarefas = [(p, L, s) for p in EF.P_VALS for L in EF.TAMANHOS for s in range(EF.N_SEMENTES[L])
               if (p, L, s) not in feitas]
    random.Random(1).shuffle(tarefas)
    print(f'{len(tarefas)} realizações a fazer', flush=True)
    if not tarefas:
        return
    os.makedirs(PASTA, exist_ok=True)
    t0 = time.time()
    with open(ARQ, 'a', encoding='utf-8') as f, \
            ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1),
                                mp_context=multiprocessing.get_context('spawn')) as ex:
        futs = [ex.submit(realizacao, a) for a in tarefas]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + '\n')
            if i % 20 == 0 or i == len(tarefas):
                f.flush()
                dt = time.time() - t0
                print(f'  {i}/{len(tarefas)}  {dt / 60:.1f} min; faltam ~{dt / i * (len(tarefas) - i) / 60:.0f} min', flush=True)
    print('pronto.')


if __name__ == '__main__':
    if '--conferir' in sys.argv:
        conferir()
    else:
        main()
