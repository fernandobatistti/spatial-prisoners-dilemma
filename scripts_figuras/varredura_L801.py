"""
Fase 1 (27/11/2026): o experimento do limiar em L = 801, para b = 1,07 e 1,29 (Seção 5.1).

Mesmo protocolo de varredura_limiar_dinamico.uma_rodada: mesmo motor, mesmas sementes (2000 + s),
mesma colônia 9 x 9, mesma detecção de ciclos (resumo BLAKE2b de 128 bits de cada estado visitado),
alcance quando um cooperador da colônia chega à distância L//2 - 1. A única mudança é o teto, de
6000 passos em vez de 3000; como o instante de decisão de cada realização é gravado, a análise
pode reproduzir depois o teto de 3000 (toda decisão com t > 3000 conta como indeciso nesse caso).

Pontos (400 sementes em cada um):
    b = 1,07: L = 801, p = 0,34; 0,35; 0,36; 0,37; 0,38
              (em L = 401 esses p já existem: grade grossa e grade fina de testes_banca.py)
    b = 1,29: L = 801, p = 0,34; 0,35; 0,36; 0,37; 0,38
              L = 401, p = 0,35 e 0,37 (os demais já existem no experimento do limiar)

Uso, na pasta scripts_figuras:
    python varredura_L801.py --conferir     # ~1-2 min: refaz 6 realizações gravadas e compara
    python varredura_L801.py --teste        # ~1 min: o paralelismo e a gravação, em L = 101
    python varredura_L801.py                # a rodada completa (~11 h com 15 processos)
    python varredura_L801.py --b 1.07       # só um valor de b
    python varredura_L801.py --processos 12 # menos processos (o padrão é núcleos - 1)
    python varredura_L801.py --resumo       # só imprime o que já foi gravado

Retomável: interrompa com Ctrl+C quando quiser; rodar o mesmo comando continua de onde parou.
Saída: limiar_dinamico_L801_moore1_eps1e-05_n09/resultados_L801.jsonl, uma linha por realização
(b, L, p, s, alc, frac, t, seg), com alc = 0 ancorou, 1 alcançou, 2 indeciso. Não altera nenhum
arquivo existente.
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import collections
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import varredura_limiar_dinamico as V   # noqa: E402

T_MAX_NOVO = 6000
N_SEMENTES = 400
PONTOS = {
    1.07: {801: [0.34, 0.35, 0.36, 0.37, 0.38]},
    1.29: {801: [0.34, 0.35, 0.36, 0.37, 0.38], 401: [0.35, 0.37]},
}
PASTA = os.path.join(AQUI, 'limiar_dinamico_L801_moore1_eps1e-05_n09')
PASTA_TESTE = os.path.join(AQUI, 'teste_varredura_L801')
NOME = 'resultados_L801.jsonl'
_DIR = None


def _iniciar(tmax):
    global _DIR
    V.T_MAX = tmax
    _DIR = V.motor.gerar_vizinhanca('moore', 1)


def _tarefa(args):
    b, L, p, s = args
    V.configurar_motor(b)
    t0 = time.time()
    alc, frac, t = V.uma_rodada(L, p, V.SEMENTE_BASE + s, _DIR)
    return dict(b=b, L=L, p=p, s=s, alc=alc, frac=frac, t=t, seg=round(time.time() - t0, 2))


def ler(arq):
    feitas = {}
    if os.path.exists(arq):
        for linha in open(arq, encoding='utf-8'):
            if linha.strip():
                r = json.loads(linha)
                feitas[(r['b'], r['L'], round(r['p'], 4), r['s'])] = r
    return feitas


def tarefas(pontos, n):
    lista = [(b, L, round(p, 4), s) for s in range(n) for b in sorted(pontos)
             for L in sorted(pontos[b]) for p in pontos[b][L]]
    return lista


def rodar(pontos, n, pasta, nproc, tmax):
    os.makedirs(pasta, exist_ok=True)
    arq = os.path.join(pasta, NOME)
    feitas = ler(arq)
    falta = [a for a in tarefas(pontos, n) if a not in feitas]
    total = len(tarefas(pontos, n))
    print(f'[L801] {total - len(falta)} de {total} realizações já gravadas; faltam {len(falta)}; '
          f'{nproc} processos; teto {tmax} passos', flush=True)
    if not falta:
        return arq
    t0 = time.time()
    ctx = multiprocessing.get_context('spawn')
    ex = ProcessPoolExecutor(max_workers=nproc, mp_context=ctx, initializer=_iniciar, initargs=(tmax,))
    feitos = 0
    try:
        with open(arq, 'a', encoding='utf-8') as f:
            futs = [ex.submit(_tarefa, a) for a in falta]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n')
                f.flush()
                feitos += 1
                if feitos % 25 == 0 or feitos == len(falta):
                    dt = time.time() - t0
                    resta = dt / feitos * (len(falta) - feitos)
                    print(f'  {feitos}/{len(falta)}  decorrido {dt / 3600:.2f} h; '
                          f'faltam ~{resta / 3600:.1f} h', flush=True)
    except KeyboardInterrupt:
        print('\n[interrompido] O que terminou está gravado; rode o mesmo comando para continuar.', flush=True)
        ex.shutdown(wait=False, cancel_futures=True)
        sys.exit(1)
    ex.shutdown()
    return arq


def resumo(arq):
    if not os.path.exists(arq):
        print(f'[resumo] nada gravado ainda em {arq}')
        return
    R = collections.defaultdict(list)
    for r in ler(arq).values():
        R[(r['b'], r['L'], round(r['p'], 4))].append(r)
    print(f"\n  {'b':>5} {'L':>4} {'p':>5} | {'n':>4} {'P_alc':>6} | {'indec.':>6} | "
          f"{'decididas depois de t=3000':>26} | {'t máx. (alc.)':>12} {'seg/realiz.':>11}")
    for k in sorted(R):
        rs = R[k]
        a = np.array([r['alc'] for r in rs])
        t = np.array([r['t'] for r in rs])
        tarde = int(((a != 2) & (t > 3000)).sum())
        tmax = int(t[a == 1].max()) if (a == 1).any() else 0
        print(f"  {k[0]:5.2f} {k[1]:4d} {k[2]:5.2f} | {len(rs):4d} {np.mean(a == 1):6.3f} | "
              f"{int((a == 2).sum()):6d} | {tarde:26d} | {tmax:12d} {np.mean([r['seg'] for r in rs]):11.1f}")


def conferir():
    """Refaz realizações gravadas no experimento do limiar (teto 3000) e compara, semente a semente."""
    _iniciar(3000)
    casos = [(1.07, 101, 0.36, 0), (1.07, 101, 0.36, 1), (1.07, 101, 0.36, 2),
             (1.29, 201, 0.36, 0), (1.29, 201, 0.36, 1), (1.29, 401, 0.36, 0)]
    ok = True
    for b, L, p, s in casos:
        d = json.load(open(os.path.join(V.PASTA, f'resultados_b{b:.4f}.json'), encoding='utf-8'))
        ent = d[f'L{L}_p{p:.4f}']
        r = _tarefa((b, L, p, s))
        igual = (r['alc'], r['frac'], r['t']) == (ent['alc'][s], ent['frac'][s], ent['t'][s])
        ok &= igual
        print(f'  b = {b}, L = {L}, p = {p}, semente {s}: {"igual" if igual else "DIFERENTE"} '
              f'({r["seg"]:.1f} s)', flush=True)
    print('  conferência: ' + ('TUDO IGUAL, pode rodar' if ok else
                               'HÁ DIFERENÇAS: não rode a Fase 1; mande esta saída'), flush=True)


def main():
    args = sys.argv[1:]
    nproc = max(1, (os.cpu_count() or 2) - 1)
    if '--processos' in args:
        nproc = int(args[args.index('--processos') + 1])
    if '--conferir' in args:
        conferir()
        return
    if '--resumo' in args:
        resumo(os.path.join(PASTA, NOME))
        return
    if '--teste' in args:
        pontos = {1.07: {101: [0.36]}, 1.29: {101: [0.36]}}
        arq = rodar(pontos, 4, PASTA_TESTE, min(nproc, 4), T_MAX_NOVO)
        resumo(arq)
        d = {b: json.load(open(os.path.join(V.PASTA, f'resultados_b{b:.4f}.json'), encoding='utf-8'))
             for b in (1.07, 1.29)}
        ok = all((r['alc'], r['frac'], r['t']) == (d[r['b']]['L101_p0.3600']['alc'][r['s']],
                                                    d[r['b']]['L101_p0.3600']['frac'][r['s']],
                                                    d[r['b']]['L101_p0.3600']['t'][r['s']])
                 for r in ler(arq).values())
        print('  teste: ' + ('as 8 realizações coincidem com as gravadas' if ok else 'HÁ DIFERENÇAS'))
        return
    pontos = PONTOS
    if '--b' in args:
        b = float(args[args.index('--b') + 1])
        pontos = {b: PONTOS[b]}
    arq = rodar(pontos, N_SEMENTES, PASTA, nproc, T_MAX_NOVO)
    resumo(arq)
    print('\npronto. Próximo passo: python analise_L801.py')


if __name__ == '__main__':
    main()
