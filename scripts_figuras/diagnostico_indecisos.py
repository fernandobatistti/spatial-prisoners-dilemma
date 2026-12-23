"""
Fase 2 (opcional, 27/11/2026): o que são as realizações indecisas do experimento do limiar.

Refaz, com teto de 20 000 passos, as realizações que ficaram indecisas em T_MAX = 3000:
  - todas as de L = 101 e L = 201 (todos os valores de b);
  - em L = 401, uma amostra sorteada (semente fixa) de até 40 em cada uma das duas células com mais
    indecisos: b = 1,45, p = 0,22 e b = 1,633, p = 0,16.
O protocolo é o de varredura_limiar_dinamico.uma_rodada (mesmas sementes, mesma ordem dos testes,
mesmo resumo BLAKE2b de 128 bits), com três registros a mais: o período do ciclo, se houver; o
último instante em que a extensão máxima da colônia, max(|x|, |y|), cresceu; e o último instante em
que a pegada (os sítios que já foram cooperadores) cresceu. Confere também que a realização segue
indecisa em t = 3000, como gravado.

Uso, na pasta scripts_figuras:
    python diagnostico_indecisos.py --teste     # ~1 min: 2 realizações de L = 101 com teto 4000
    python diagnostico_indecisos.py             # a rodada completa (~3-4 h com 15 processos)
    python diagnostico_indecisos.py --resumo    # só o resumo do que já foi gravado

Retomável (Ctrl+C e o mesmo comando continua). Saída:
diagnostico_indecisos_moore1_eps1e-05_n09/indecisos_T20000.jsonl e, com --resumo ou ao fim,
resultados_verificacao/diagnostico_indecisos.txt. Não altera nenhum arquivo existente.
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import collections
import glob
import hashlib
import io
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import varredura_limiar_dinamico as V   # noqa: E402

T_DIAG = 20000
AMOSTRA_401 = {(1.45, 0.22): 40, (1.633, 0.16): 40}
PASTA = os.path.join(AQUI, 'diagnostico_indecisos_moore1_eps1e-05_n09')
NOME = 'indecisos_T20000.jsonl'
SAIDA = os.path.join(AQUI, 'resultados_verificacao', 'diagnostico_indecisos.txt')
_DIR = None


def _iniciar():
    global _DIR
    _DIR = V.motor.gerar_vizinhanca('moore', 1)


def _hash(grid):
    return hashlib.blake2b(grid.astype(np.int8).tobytes(), digest_size=16).digest()


def _tarefa(args):
    b, L, p, s, tmax = args
    motor = V.motor
    V.configurar_motor(b)
    t0 = time.time()
    np.random.seed(V.SEMENTE_BASE + s)
    grid, paredes, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
    ativo, ell, ux, uy = motor.construir_substrato(grid, colonia, origem, L, _DIR)
    comp = ell >= 0
    cheb = np.maximum(np.abs(ux), np.abs(uy))
    borda = comp & (cheb >= L // 2 - 1)
    PM = motor.matriz_payoff()
    inv = motor.ESTRATEGIA_INVASOR
    di = np.zeros((1, 1), np.int32)
    du = np.zeros((1, 1))
    vistos = {_hash(grid): 0}
    pegada = (grid == inv) & comp
    n_peg = int(pegada.sum())
    ext_max, t_ext, t_peg, ext_3000 = -1, 0, 0, None
    pausa_max, fim_pausa = 0, 0          # maior intervalo sem a extensão crescer, e quando ele acabou
    res, per, t = 'indeciso', None, 0
    for t in range(1, tmax + 1):
        _, _, pay = motor.censo_e_payoff_numba(grid, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], _DIR)
        grid = motor.escolha_racional_numba(grid, pay, L, 0.0, 0.0, _DIR, di, du)
        grid[~ativo] = motor.INDICE_BURACO
        X = (grid == inv) & comp
        if X.any():
            e = int(cheb[X].max())
            if e > ext_max:
                if t - t_ext > pausa_max:
                    pausa_max, fim_pausa = t - t_ext, t
                ext_max, t_ext = e, t
            pegada |= X
            n = int(pegada.sum())
            if n > n_peg:
                n_peg, t_peg = n, t
        if t == 3000:
            ext_3000 = int(cheb[X].max()) if X.any() else 0
        if (X & borda).any():
            res = 'alcancou'
            break
        if not X.any():
            res = 'extinta'
            break
        h = _hash(grid)
        if h in vistos:
            res, per = 'ciclo', t - vistos[h]
            break
        vistos[h] = t
    return dict(b=b, L=L, p=p, s=s, res=res, t=t, periodo=per, t_ext=t_ext, ext_max=ext_max,
                ext_3000=ext_3000, t_pegada=t_peg, pausa_max=pausa_max, fim_pausa=fim_pausa,
                lim=L // 2 - 1, confere_3000=(t > 3000), seg=round(time.time() - t0, 1))


def escolher(tmax):
    tarefas = []
    rng = np.random.default_rng(27112026)
    for arq in sorted(glob.glob(os.path.join(V.PASTA, 'resultados_b*.json'))):
        b = float(os.path.basename(arq).split('_b')[1][:-5])
        d = json.load(open(arq, encoding='utf-8'))
        for k, e in d.items():
            if k.startswith('_'):
                continue
            L, p = e['L'], round(e['p'], 4)
            ind = [s for s, a in enumerate(e['alc']) if a == 2]
            if L in (101, 201):
                tarefas += [(b, L, p, s, tmax) for s in ind]
            elif L == 401 and (b, round(p, 2)) in AMOSTRA_401 and ind:
                n = min(AMOSTRA_401[(b, round(p, 2))], len(ind))
                tarefas += [(b, L, p, int(s), tmax) for s in sorted(rng.choice(ind, n, replace=False))]
    return tarefas


def ler(arq):
    feitas = {}
    if os.path.exists(arq):
        for l in open(arq, encoding='utf-8'):
            if l.strip():
                r = json.loads(l)
                feitas[(r['b'], r['L'], round(r['p'], 4), r['s'])] = r
    return feitas


def resumo(arq):
    buf = io.StringIO()

    def out(s=''):
        print(s)
        buf.write(s + '\n')
    R = list(ler(arq).values())
    if not R:
        out('[resumo] nada gravado ainda')
        return
    out(f'DIAGNÓSTICO DOS INDECISOS: {len(R)} realizações refeitas com teto maior que 3000')
    nao = [r for r in R if not r['confere_3000']]
    out(f'decididas antes de t = 3000 (não deveriam): {len(nao)}' + ('  <- mande esta saída' if nao else ''))
    out(f"\n  {'b':>5} {'L':>4} {'p':>5} | {'n':>3} | {'ciclo':>5} {'alcançou':>8} {'extinta':>7} {'indeciso':>8} | "
        f"{'períodos (mín-máx)':>18} | {'extensão parada antes de t=1000':>31}")
    G = collections.defaultdict(list)
    for r in R:
        G[(r['b'], r['L'], round(r['p'], 4))].append(r)
    for k in sorted(G):
        rs = G[k]
        c = collections.Counter(r['res'] for r in rs)
        per = [r['periodo'] for r in rs if r['periodo']]
        parada = sum(r['t_ext'] < 1000 for r in rs if r['res'] != 'alcancou')
        nao_alc = sum(r['res'] != 'alcancou' for r in rs)
        out(f"  {k[0]:5.3f} {k[1]:4d} {k[2]:5.2f} | {len(rs):3d} | {c['ciclo']:5d} {c['alcancou']:8d} "
            f"{c['extinta']:7d} {c['indeciso']:8d} | "
            f"{(f'{min(per)}-{max(per)}' if per else '-'):>18} | {parada:>14d} de {nao_alc:<14d}")
    def milhar(n):
        return f'{n:,}'.replace(',', '\\,')

    out('\nPor tamanho (linhas da tabela em LaTeX: L, refeitas, ciclo, alcançam, seguem indecisas,'
        ' períodos dos ciclos, frente parada antes de t = 1000):')
    grupos = [(str(L), [r for r in R if r['L'] == L]) for L in (101, 201, 401)] + [('total', R)]
    for nome, rs in grupos:
        if not rs:
            continue
        c = collections.Counter(r['res'] for r in rs)
        per = [r['periodo'] for r in rs if r['periodo']]
        nao = [r for r in rs if r['res'] != 'alcancou']
        parada = sum(r['t_ext'] < 1000 for r in nao)
        faixa = f'${milhar(min(per))}$ a ${milhar(max(per))}$' if per else '--'
        rot = f'${nome}$' if nome != 'total' else 'total'
        out(f"        {rot} & ${len(rs)}$ & ${c['ciclo']}$ & ${c['alcancou']}$ & ${c['indeciso']}$ & "
            f"{faixa} & ${parada}$ de ${len(nao)}$ \\\\")
    for L in (101, 201, 401):
        rs = [r for r in R if r['L'] == L]
        if rs:
            c = collections.Counter(r['res'] for r in rs)
            out(f'\n  L = {L}: {len(rs)} refeitas; ciclo {c["ciclo"]}, alcançou {c["alcancou"]}, '
                f'extinta {c["extinta"]}, seguem indecisas {c["indeciso"]}')
            for r in [r for r in rs if r['res'] == 'alcancou']:
                out(f"     alcançou: b = {r['b']}, p = {r['p']}, semente {r['s']}, em t = {r['t']}; maior "
                    f"intervalo com a extensão parada: {r['pausa_max']} passos, até t = {r['fim_pausa']}")
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    open(SAIDA, 'w', encoding='utf-8').write(buf.getvalue())
    print(f'\n(gravado em {SAIDA})')


def main():
    args = sys.argv[1:]
    arq = os.path.join(PASTA, NOME)
    if '--resumo' in args:
        resumo(arq)
        return
    nproc = max(1, (os.cpu_count() or 2) - 1)
    if '--processos' in args:
        nproc = int(args[args.index('--processos') + 1])
    if '--teste' in args:
        tarefas = [t[:4] + (4000,) for t in escolher(4000) if t[1] == 101][:2]
        arq = os.path.join(AQUI, 'teste_diagnostico_indecisos', NOME)
        nproc = min(nproc, 2)
    else:
        tarefas = escolher(T_DIAG)
    os.makedirs(os.path.dirname(arq), exist_ok=True)
    feitas = ler(arq)
    falta = [a for a in tarefas if a[:4] not in feitas]
    por_L = collections.Counter(a[1] for a in tarefas)
    print(f'[indecisos] {len(tarefas)} realizações ({dict(por_L)}); faltam {len(falta)}; {nproc} processos',
          flush=True)
    if falta:
        t0 = time.time()
        ctx = multiprocessing.get_context('spawn')
        ex = ProcessPoolExecutor(max_workers=nproc, mp_context=ctx, initializer=_iniciar)
        feitos = 0
        try:
            with open(arq, 'a', encoding='utf-8') as f:
                # as mais caras (L maiores) primeiro, para o fim da rodada não ficar com um processo só
                futs = [ex.submit(_tarefa, a) for a in sorted(falta, key=lambda a: -a[1])]
                for fu in as_completed(futs):
                    f.write(json.dumps(fu.result()) + '\n')
                    f.flush()
                    feitos += 1
                    if feitos % 10 == 0 or feitos == len(falta):
                        dt = time.time() - t0
                        print(f'  {feitos}/{len(falta)}  decorrido {dt / 3600:.2f} h', flush=True)
        except KeyboardInterrupt:
            print('\n[interrompido] O que terminou está gravado; rode o mesmo comando para continuar.')
            ex.shutdown(wait=False, cancel_futures=True)
            sys.exit(1)
        ex.shutdown()
    resumo(arq)


if __name__ == '__main__':
    main()
