"""
O experimento da frente (Seção 5.3) com <r>, <r^2> e flag 'ativa' (colônia não ancorada).
Em paralelo e retomável.

Modo original da dissertação (preservado):
    python espalhamento_rmedio.py --conferir           # valida otimização contra JSON gravado
    python espalhamento_rmedio.py                      # b = 1,07 (L = 201, 401)
    python espalhamento_rmedio.py --b 1.45             # segundo degrau
    python espalhamento_rmedio.py --b 1.55             # terceiro degrau

Modo crítico em redes maiores (teste do expoente assintótico em p ~ p*_c):
    python espalhamento_rmedio.py --critico --L 1001
    python espalhamento_rmedio.py --critico --L 2001 --p 0.357,0.358,0.359
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import argparse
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

P_POR_B = {
    1.07: [0.00, 0.20, 0.30, 0.34, 0.36, 0.40],
    1.45: [0.00, 0.12, 0.18, 0.20, 0.21, 0.24],
    1.55: [0.00, 0.08, 0.11, 0.12, 0.13, 0.15],
}

P_CRITICO_PADRAO = {
    1.07: [0.354, 0.356, 0.358, 0.360, 0.362],
}

_orig = EF.motor.observaveis_colonia


def _obs_com_rmedio(colonia, ell, ux, uy, labels, tam, px, py, L):
    obs = _orig(colonia, ell, ux, uy, labels, tam, px, py, L)
    sel = colonia & (ell >= 0)
    obs['r_medio'] = float(
        np.sqrt(ux[sel].astype(np.float64) ** 2 + uy[sel].astype(np.float64) ** 2).mean()
    ) if sel.any() else float('nan')
    return obs


EF.motor.observaveis_colonia = _obs_com_rmedio
if 'r_medio' not in EF.CAMPOS:
    EF.CAMPOS = tuple(EF.CAMPOS) + ('r_medio',)

_DIR = None
_CONF_B = None


def realizacao(args):
    global _DIR, _CONF_B
    p, L, s, b, t_max, n_check, parar_na_borda = args
    EF.B = b
    EF.T_MAX = t_max
    EF.N_CHECK = n_check
    if _DIR is None or _CONF_B != b:
        EF.configurar_motor()
        _DIR = EF.motor.gerar_vizinhanca('moore', 1)
        _CONF_B = b
    buffers = (
        np.zeros((L, L), np.int32), np.zeros(L * L, np.int32), np.zeros(L * L, np.int32),
        np.zeros((L, L), np.int32), np.zeros((L, L), np.int32), np.zeros(L * L + 1, np.bool_),
        np.zeros(L * L + 1, np.bool_), np.zeros(L * L + 1, np.bool_),
    )
    serie = EF.uma_rodada(L, p, EF.SEMENTE_BASE + s, _DIR, buffers,
                          parar_na_borda=parar_na_borda)
    return dict(p=p, L=L, s=s, serie=serie)


def conferir():
    ok = True
    for p in (0.36,):
        arq = os.path.join(EF.PASTA, f'espalhamento_p{p:.4f}.json')
        if not os.path.exists(arq):
            print('  não achei os dados gravados do experimento da frente; pule a conferência')
            return
        antigo = json.load(open(arq, encoding='utf-8'))['L201']['series']
        for s in range(2):
            r = realizacao((p, 201, s, 1.07, 2000, 60, False))['serie']
            igual_r2 = (r['R2_origem'] == antigo[s]['R2_origem'])
            igual_n = (r['N_col'] == antigo[s]['N_col'])
            igual_v = (r['valido_geom'] == antigo[s]['valido_geom'])
            igual_c = (r['n_comp_colonia'] == antigo[s]['n_comp_colonia'])
            igual = igual_r2 and igual_n and igual_v and igual_c
            ok &= igual
            print(f'  p = {p}, L = 201, semente {s}: '
                  f'R2={"OK" if igual_r2 else "DIF"}, '
                  f'N_col={"OK" if igual_n else "DIF"}, '
                  f'valido_geom={"OK" if igual_v else "DIF"}, '
                  f'n_comp={"OK" if igual_c else "DIF"}', flush=True)
    print('  conferência: ' + ('tudo idêntico bit a bit!' if ok else 'HÁ DIFERENÇAS (não rode o resto; avise)'))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conferir', action='store_true')
    ap.add_argument('--b', type=float, default=1.07)
    ap.add_argument('--critico', action='store_true',
                    help='Modo de teste do expoente em torno de p*_c em redes grandes')
    ap.add_argument('--L', type=int, default=1001, help='Tamanho da rede no modo --critico')
    ap.add_argument('--p', type=str, default=None,
                    help='Lista de valores de p separados por vírgula (ex: 0.354,0.356,0.358,0.360,0.362)')
    ap.add_argument('--sementes', type=int, default=60, help='Número de realizações por p no modo --critico')
    ap.add_argument('--tmax', type=int, default=None, help='T_MAX no modo --critico')
    ap.add_argument('--ncheck', type=int, default=60, help='Número de instantes log-espaçados')
    ap.add_argument('--workers', type=int, default=None, help='Número de processos paralelos')
    return ap.parse_args()


def main():
    args = parse_args()
    if args.conferir:
        conferir()
        return

    b = args.b
    if args.critico:
        L = args.L
        t_max = args.tmax if args.tmax is not None else (1500 if L <= 1200 else 2000)
        n_check = args.ncheck
        if args.p is not None:
            p_vals = [round(float(x.strip()), 6) for x in args.p.split(',') if x.strip()]
        elif b in P_CRITICO_PADRAO:
            p_vals = P_CRITICO_PADRAO[b]
        else:
            raise SystemExit(f'[ERRO] Informe --p explicitamente para b={b} no modo --critico.')
        tamanhos = [L]
        n_sementes = {L: args.sementes}
        parar_na_borda = True
        pasta = os.path.join(AQUI, f'espalhamento_rmedio_critico_b{b:.4f}_L{L}_moore1_n0{EF.LADO_COLONIA}')
    else:
        if b not in P_POR_B:
            raise SystemExit(f'[ERRO] b={b} não está em P_POR_B; use --critico com --p.')
        p_vals = P_POR_B[b]
        tamanhos = list(EF.TAMANHOS)
        n_sementes = dict(EF.N_SEMENTES)
        t_max = EF.T_MAX
        n_check = EF.N_CHECK
        parar_na_borda = False
        pasta = os.path.join(AQUI, f'espalhamento_rmedio_b{b:.4f}_moore1_n0{EF.LADO_COLONIA}')

    arq = os.path.join(pasta, 'rmedio.jsonl')
    meta_arq = os.path.join(pasta, 'meta.json')

    if args.critico:
        os.makedirs(pasta, exist_ok=True)
        meta_novo = dict(
            b=b, L=tamanhos[0], t_max=t_max, n_check=n_check,
            lado_colonia=EF.LADO_COLONIA, parar_na_borda=parar_na_borda,
            instantes=EF.instantes(t_max, n_check),
        )
        if os.path.exists(meta_arq):
            meta_ant = json.load(open(meta_arq, encoding='utf-8'))
            for k in ('b', 'L', 't_max', 'n_check', 'lado_colonia'):
                if meta_ant.get(k) != meta_novo[k]:
                    raise SystemExit(f'[ERRO] meta.json existente em {pasta} difere em {k}: '
                                     f'{meta_ant.get(k)} vs {meta_novo[k]}')
            p_salvos = set(meta_ant.get('p_vals', [])) | set(p_vals)
            meta_novo['p_vals'] = sorted(p_salvos)
        else:
            meta_novo['p_vals'] = sorted(p_vals)
        json.dump(meta_novo, open(meta_arq, 'w', encoding='utf-8'), indent=2)

    feitas = set()
    if os.path.exists(arq):
        for l in open(arq, encoding='utf-8'):
            if l.strip():
                r = json.loads(l)
                feitas.add((round(float(r['p']), 6), int(r['L']), int(r['s'])))

    tarefas = [
        (p, L, s, b, t_max, n_check, parar_na_borda)
        for p in p_vals
        for L in tamanhos
        for s in range(n_sementes[L])
        if (round(float(p), 6), int(L), int(s)) not in feitas
    ]
    random.Random(1).shuffle(tarefas)

    cpu = os.cpu_count() or 2
    Lmax = max(tamanhos)
    if args.workers is not None:
        workers = max(1, args.workers)
    elif Lmax >= 1500:
        workers = min(max(1, cpu - 1), 6)
    elif Lmax >= 1000:
        workers = min(max(1, cpu - 1), 10)
    else:
        workers = max(1, cpu - 1)

    print(f'Pasta: {os.path.basename(pasta)}', flush=True)
    print(f'b={b}, L={tamanhos}, p={p_vals}, T_MAX={t_max}, parar_na_borda={parar_na_borda}', flush=True)
    print(f'{len(tarefas)} realizações a fazer ({len(feitas)} já gravadas) | {workers} workers', flush=True)
    if not tarefas:
        return

    os.makedirs(pasta, exist_ok=True)
    t0 = time.time()
    bloco_flush = 5 if Lmax >= 1000 else 20
    with open(arq, 'a', encoding='utf-8') as f, \
            ProcessPoolExecutor(max_workers=workers,
                                mp_context=multiprocessing.get_context('spawn')) as ex:
        futs = [ex.submit(realizacao, a) for a in tarefas]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + '\n')
            if i % bloco_flush == 0 or i == len(tarefas):
                f.flush()
                dt = time.time() - t0
                rest = dt / i * (len(tarefas) - i) / 60
                print(f'  {i}/{len(tarefas)}  {dt / 60:.1f} min; faltam ~{rest:.0f} min', flush=True)
    print('pronto.')


if __name__ == '__main__':
    main()