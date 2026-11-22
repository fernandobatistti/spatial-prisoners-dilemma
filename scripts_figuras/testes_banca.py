"""
Três testes pedidos pela avaliação externa, em paralelo e retomáveis.

    python testes_banca.py --conferir   # ~2 min: refaz sementes do experimento do limiar e compara
    python testes_banca.py              # as três partes, em sequência

F, grade fina perto do limiar (Seção 5.1): b = 1,07, p de 0,330 a 0,380 com passo 0,0025,
   L = 201 e 401, 400 realizações; o mesmo protocolo de varredura_limiar_dinamico.uma_rodada.
N, tamanho da colônia inicial (Seção 5.1): b = 1,07, L = 201, colônias de 5 x 5 e 15 x 15
   (a usada no trabalho é 9 x 9), p = 0,30 a 0,40 com passo 0,02, 400 realizações.
H, horizonte da fronteira com mutação (Seção 5.4): b = 1,07, mu = 3e-3, p = 0,40 a 0,56 com
   passo 0,02; horizontes de 10/mu e 100/mu passos (o de 30/mu já foi medido); 400 realizações
   em L = 101 e 100 (horizonte 10/mu) ou 50 (horizonte 100/mu) em L = 201.
Todas com as mesmas sementes dos outros experimentos.
Saída: testes_banca_moore1_eps1e-05/{F_grade_fina,N_colonia,H_horizonte}.jsonl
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
import varredura_limiar_dinamico as V   # noqa: E402
import mutacao_v2 as MV                  # noqa: E402

B = 1.07
P_F = [round(0.33 + 0.0025 * k, 4) for k in range(21)]
P_N = [0.30, 0.32, 0.34, 0.36, 0.38, 0.40]
P_H = [round(0.40 + 0.02 * k, 2) for k in range(9)]
N_F, N_N = 400, 400
N_H = {(10, 101): 400, (10, 201): 100, (100, 101): 400, (100, 201): 50}
PASTA = os.path.join(AQUI, 'testes_banca_moore1_eps1e-05')
if '--teste' in sys.argv:
    P_F, P_N, P_H = [0.35], [0.36], [0.46]
    N_F = N_N = 2
    N_H = {(10, 101): 2, (10, 201): 1, (100, 101): 1, (100, 201): 1}
    PASTA = os.path.join(AQUI, 'teste_testes_banca')
_DIR = None


def _tarefa(args):
    global _DIR
    parte, L, p, extra, s = args
    if parte in ('F', 'N'):
        if _DIR is None:
            _DIR = V.motor.gerar_vizinhanca('moore', 1)
        V.LADO_COLONIA = extra
        V.configurar_motor(B)
        c, fr, t = V.uma_rodada(L, p, V.SEMENTE_BASE + s, _DIR)
        return dict(parte=parte, L=L, p=p, n0=extra, s=s, alc=c, frac=fr, t=t)
    MV.T_TETO = 10 ** 7
    MV.K_TEMPO = float(extra)
    r = MV.uma_rodada(L, p, B, 3e-3, 1.0, s, t_pos=500)
    return dict(parte=parte, L=L, p=p, K=extra, s=s, t_alc=r['t_alc'], t_nuc=r['t_nuc'], t_fim=r['t_fim'])


def ler(nome):
    arq = os.path.join(PASTA, nome + '.jsonl'); feitas = set()
    if os.path.exists(arq):
        for l in open(arq, encoding='utf-8'):
            if l.strip():
                r = json.loads(l)
                feitas.add((r['parte'], r['L'], r['p'], r.get('n0', r.get('K')), r['s']))
    return feitas


def rodar(nome, tarefas):
    feitas = ler(nome)
    falta = [a for a in tarefas if a not in feitas]
    random.Random(1).shuffle(falta)
    print(f'[{nome}] {len(falta)} realizações a fazer (de {len(tarefas)})', flush=True)
    if not falta:
        return
    os.makedirs(PASTA, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(PASTA, nome + '.jsonl'), 'a', encoding='utf-8') as f, \
            ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1),
                                mp_context=multiprocessing.get_context('spawn')) as ex:
        futs = [ex.submit(_tarefa, a) for a in falta]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + '\n')
            if i % 50 == 0 or i == len(falta):
                f.flush(); dt = time.time() - t0
                print(f'  [{nome}] {i}/{len(falta)}  {dt / 3600:.2f} h; faltam ~{dt / i * (len(falta) - i) / 3600:.1f} h', flush=True)


def conferir():
    dados = V.carregar(B)
    ok = True
    for p, L in ((0.34, 201), (0.36, 401)):
        ent = dados[f'L{L}_p{p:.4f}']
        for s in range(2):
            r = _tarefa(('F', L, p, 9, s))
            igual = (r['alc'], r['frac'], r['t']) == (ent['alc'][s], ent['frac'][s], ent['t'][s])
            ok &= igual
            print(f'  p = {p}, L = {L}, semente {s}: {"igual" if igual else "DIFERENTE"}', flush=True)
    print('  conferência: ' + ('tudo igual' if ok else 'HÁ DIFERENÇAS (não rode o resto; me avise)'))


def main():
    rodar('F_grade_fina', [('F', L, p, 9, s) for p in P_F for L in (201, 401) for s in range(N_F)])
    rodar('N_colonia', [('N', 201, p, n0, s) for p in P_N for n0 in (5, 15) for s in range(N_N)])
    rodar('H_horizonte', [('H', L, p, K, s) for (K, L), n in N_H.items() for p in P_H for s in range(n)])
    for nome in ('F_grade_fina', 'N_colonia', 'H_horizonte'):
        print(f'  {nome}: {len(ler(nome))} realizações gravadas')
    print('pronto.')


if __name__ == '__main__':
    if '--conferir' in sys.argv:
        conferir()
    else:
        main()
