"""
teste5.py — Teste 5: a cota superior sem ajuste e as causas da inversão do colchete, com as regras de
decisão fixadas antes de rodar (claude/preregistro_teste5.md no projeto; cópia em
_revisao_2026-12-10_teste5/PREREGISTRO_teste5.md, 10/12/2026). Só simula; a análise é analise_teste5.py.

Quatro partes (400 sementes por ponto, s = 0 a 399, as mesmas 2000 + s de sempre; colônia 9 x 9; mesmos
testes de parada; a realização é a de testes_degraus.uma_rodada_marcos, com marcos em t = 3000, 6000,
12 000 e 24 000, os menores que o teto):
  Parte A  a cauda de P_alc em L = 1601, para apertar a cota p0 (o primeiro p a partir do qual nenhuma
           colônia alcança): os p entre o último com alcance e o primeiro sem, no Teste 4 e nos Testes 1 e 2.
           Teto 12 000.
  Parte B  grade de passo 0,0025 dentro das duas casas em que o colchete se inverteu (b = 1,55, de 0,13 a
           0,14; b = 1,633, de 0,14 a 0,15), em L = 401, 801 e 1601, para medir o erro de interpolar
           dentro da casa. Tetos de 20 000 (401 e 801) e 12 000 (1601), os do Teste 4.
  Parte C  as 478 realizações de b = 1,633 em L = 1601 que seguiam indecisas em t = 12 000 no Teste 4,
           refeitas com teto de 48 000, para saber quantas alcançam a borda depois.
  Parte D  o sétimo tamanho, L = 3201, nos seis valores de b, na grade que analise_teste5.py fixa pela
           regra do pré-registro depois das Partes A e B (resultados_verificacao/grade_3201_teste5.json).
           Teto 24 000.

Uso, na pasta scripts_figuras (a mesma de engine_v2.py, rodada_janela.py e testes_degraus.py):
    python analise_teste5.py --previsoes        # ANTES de tudo: guarda as previsões (minutos)
    python teste5.py --teste                    # ~5 min: refaz 8 realizações do Teste 4 e confere
    python teste5.py --partes A,B,C             # estimativa: 15 a 30 h com 15 processos
    python analise_teste5.py                    # análise de A, B e C; fixa a grade da Parte D
    python teste5.py --partes D                 # estimativa: 1 a 4 dias com 15 processos
    python analise_teste5.py                    # análise completa
    python teste5.py --processos 10             # combina com as opções acima
    python teste5.py --resumo
Retomável: Ctrl+C e o mesmo comando continua de onde parou. A ordem é semente por semente, em todos os
pontos da parte ao mesmo tempo: se for preciso parar a Parte D antes do fim, todos os pontos ficam com o
mesmo número de sementes, e a análise usa as que estiverem completas.
Memória: ~0,3 GB por processo até L = 1601 e ~0,6 GB em L = 3201 (15 processos: ~9 GB).
Saída: teste5_moore1_eps1e-05_n09/resultados.jsonl, uma linha por realização, no formato do Teste 4:
(parte, b, L, p, s, alc, frac, t, teto, marcos, seg); alc = 0 travou, 1 alcançou, 2 indeciso.
Não altera nenhum arquivo existente.
"""
import collections
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np  # noqa: E402,F401

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import testes_degraus as TD  # noqa: E402

RJ = TD.RJ
V = TD.V
motor = V.motor
N_SEMENTES = 400
MARCOS = (3000, 6000, 12000, 24000)
PASTA = os.path.join(AQUI, 'teste5_moore1_eps1e-05_n09')
PASTA_TESTE = os.path.join(AQUI, 'teste_teste5')
NOME = 'resultados.jsonl'
ARQ_T4 = os.path.join(AQUI, 'testes_degraus_moore1_eps1e-05_n09', 'resultados.jsonl')
ARQ_GRADE_D = os.path.join(AQUI, 'resultados_verificacao', 'grade_3201_teste5.json')
_DIR = None

# Fixado no pré-registro (10/12/2026)
PONTOS = {
    'A': {1.07: {1601: [0.3675]},
          1.29: {1601: [0.365, 0.370, 0.375, 0.380]},
          1.367: {1601: [0.2225, 0.225, 0.2275]},
          1.45: {1601: [0.2225, 0.225, 0.2275]},
          1.55: {1601: [0.1425, 0.145, 0.1475]},
          1.633: {1601: [0.1525, 0.155, 0.1575]}},
    'B': {1.55: {L: [0.1325, 0.135, 0.1375] for L in (401, 801, 1601)},
          1.633: {L: [0.1425, 0.145, 0.1475] for L in (401, 801, 1601)}},
}
TETO = {('A', 1601): 12000, ('B', 401): 20000, ('B', 801): 20000, ('B', 1601): 12000,
        ('C', 1601): 48000, ('D', 3201): 24000, ('T', 801): 20000, ('T', 1601): 12000}


def _iniciar():
    global _DIR
    _DIR = motor.gerar_vizinhanca('moore', 1)
    RJ.uma_rodada_janela(31, 0.3, 1, _DIR, 5)


def _tarefa(args):
    parte, b, L, p, s, tmax = args
    V.configurar_motor(b)
    t0 = time.time()
    alc, frac, t, reg = TD.uma_rodada_marcos(L, p, V.SEMENTE_BASE + s, _DIR, tmax, MARCOS)
    return dict(parte=parte, b=b, L=L, p=p, s=s, alc=alc, frac=frac, t=t, teto=tmax,
                marcos={str(m): v for m, v in sorted(reg.items())}, seg=round(time.time() - t0, 2))


def chave(r):
    return (r['parte'], r['b'], r['L'], round(r['p'], 4), r['s'])


def ler(arq):
    feitas = {}
    if os.path.exists(arq):
        for linha in open(arq, encoding='utf-8'):
            if linha.strip():
                r = json.loads(linha)
                feitas[chave(r)] = r
    return feitas


def pontos_c():
    """Parte C: as realizações de b = 1,633, L = 1601 indecisas no fim (t = 12 000) do Teste 4."""
    if not os.path.exists(ARQ_T4):
        sys.exit(f'[ERRO] não achei {ARQ_T4} (dados do Teste 4)')
    lista = []
    for linha in open(ARQ_T4, encoding='utf-8'):
        if linha.strip():
            r = json.loads(linha)
            if round(r['b'], 4) == 1.633 and r['L'] == 1601 and r['alc'] == 2:
                lista.append(('C', 1.633, 1601, round(r['p'], 4), r['s']))
    return sorted(lista, key=lambda a: (a[4], a[3]))


def pontos_d():
    if not os.path.exists(ARQ_GRADE_D):
        sys.exit(f'[ERRO] não achei {ARQ_GRADE_D}. A grade de L = 3201 sai das Partes A e B: termine as duas e '
                 'rode python analise_teste5.py antes.')
    g = json.load(open(ARQ_GRADE_D, encoding='utf-8'))
    print(f"[teste5] grade de L = 3201 fixada em {g['gravado_em']}: "
          + '; '.join(f"b = {b}: {', '.join(f'{p:.4f}' for p in ps)}" for b, ps in g['grade'].items()),
          flush=True)
    return {float(b): {3201: [round(p, 4) for p in ps]} for b, ps in g['grade'].items()}


def tarefas(partes, n):
    """Semente por semente, em todos os pontos da parte (uma rodada interrompida deixa sementes
    completas em todos os pontos)."""
    lista = []
    for parte in partes:
        if parte == 'C':
            lista += pontos_c()
            continue
        pts = PONTOS[parte] if parte in PONTOS else pontos_d()
        for s in range(n):
            for b in sorted(pts):
                for L in sorted(pts[b], reverse=True):
                    for p in pts[b][L]:
                        lista.append((parte, b, L, round(p, 4), s))
    return lista


def rodar(lista, pasta, nproc):
    os.makedirs(pasta, exist_ok=True)
    arq = os.path.join(pasta, NOME)
    feitas = ler(arq)
    falta = [a for a in lista if a not in feitas]
    print(f'[teste5] {len(lista) - len(falta)} de {len(lista)} realizações já gravadas; faltam {len(falta)}; '
          f'{nproc} processos', flush=True)
    if not falta:
        return arq
    t0 = time.time()
    ctx = multiprocessing.get_context('spawn')
    ex = ProcessPoolExecutor(max_workers=nproc, mp_context=ctx, initializer=_iniciar)
    feitos = 0
    passo = 20 if any(a[2] == 3201 for a in falta) else 200
    try:
        with open(arq, 'a', encoding='utf-8') as f:
            futs = [ex.submit(_tarefa, a + (TETO[(a[0], a[2])],)) for a in falta]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n')
                f.flush()
                feitos += 1
                if feitos % passo == 0 or feitos == len(falta):
                    dt = time.time() - t0
                    print(f'  {feitos}/{len(falta)}  decorrido {dt / 3600:.2f} h; faltam ~'
                          f'{dt / feitos * (len(falta) - feitos) / 3600:.1f} h', flush=True)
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
        R[(r['parte'], r['b'], r['L'], round(r['p'], 4))].append(r)
    print(f"\n  {'parte':>5} {'b':>6} {'L':>5} {'p':>7} | {'n':>4} | {'alc.':>4} {'trav.':>5} {'indec.':>6} | "
          f"{'teto':>6} | {'h de processador':>16}")
    for k in sorted(R):
        rs = R[k]
        a = collections.Counter(r['alc'] for r in rs)
        print(f'  {k[0]:>5} {k[1]:6.3f} {k[2]:5d} {k[3]:7.4f} | {len(rs):4d} | {a[1]:4d} {a[0]:5d} {a[2]:6d} | '
              f"{rs[0]['teto']:6d} | {sum(r['seg'] for r in rs) / 3600:16.2f}")


def teste(nproc):
    """Refaz 8 realizações do Teste 4 com este programa e confere desfecho, território, instante e marcos."""
    if not os.path.exists(ARQ_T4):
        sys.exit(f'[ERRO] não achei {ARQ_T4}')
    alvo = {}
    for linha in open(ARQ_T4, encoding='utf-8'):
        if linha.strip():
            r = json.loads(linha)
            k = (round(r['b'], 4), r['L'], round(r['p'], 4), r['s'])
            if (k[:3] == (1.55, 801, 0.16) and k[3] < 4) or (k[:3] == (1.633, 1601, 0.17) and r['alc'] == 2):
                alvo[k] = r
    escolhidos = sorted(k for k in alvo if k[1] == 801)[:4] + sorted(k for k in alvo if k[1] == 1601)[:4]
    lista = [('T', b, L, p, s) for (b, L, p, s) in escolhidos]
    arq = rodar(lista, PASTA_TESTE, min(nproc, 4))
    ok = True
    for r in ler(arq).values():
        k = (round(r['b'], 4), r['L'], round(r['p'], 4), r['s'])
        if k not in alvo:
            continue
        a = alvo[k]
        mesmo = (r['alc'], r['frac'], r['t']) == (a['alc'], a['frac'], a['t'])
        mesmo &= all(r['marcos'].get(m) == v for m, v in a['marcos'].items())
        ok &= mesmo
        print(f"  b = {k[0]}, L = {k[1]}, p = {k[2]}, s = {k[3]}: "
              + ('igual' if mesmo else f"DIFERENTE: {(r['alc'], r['frac'], r['t'])} contra {(a['alc'], a['frac'], a['t'])}"))
    print('  teste: ' + ('as 8 realizações coincidem com as do Teste 4' if ok else 'HÁ DIFERENÇAS: não rode as partes; '
                         'mande esta saída'))


def main():
    args = sys.argv[1:]
    nproc = max(1, min(15, (os.cpu_count() or 2) - 1))
    if '--processos' in args:
        nproc = int(args[args.index('--processos') + 1])
    if '--resumo' in args:
        resumo(os.path.join(PASTA, NOME))
        return
    if '--teste' in args:
        teste(nproc)
        return
    if '--partes' not in args:
        sys.exit('[ERRO] diga as partes: --partes A,B,C  ou  --partes D  (ou --teste, --resumo)')
    partes = [x.strip().upper() for x in args[args.index('--partes') + 1].split(',') if x.strip()]
    if any(x not in 'ABCD' for x in partes):
        sys.exit('[ERRO] partes válidas: A, B, C e D')
    arq = rodar(tarefas(partes, N_SEMENTES), PASTA, nproc)
    resumo(arq)
    print('\npronto. Próximo passo: python analise_teste5.py')


if __name__ == '__main__':
    main()
