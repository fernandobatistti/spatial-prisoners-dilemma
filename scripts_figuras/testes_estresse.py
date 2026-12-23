"""
testes_estresse.py — dois testes de estresse do artigo 1, com previsões e regras de decisão fixadas
ANTES de rodar (PREREGISTRO_testes.md, 08/12/2026). Simula; a análise é analise_testes_estresse.py.

Cada realização é a de varredura_limiar_dinamico.uma_rodada (mesmo substrato, mesmas sementes
2000 + s, mesma colônia 9 x 9, mesmos testes de parada), calculada por rodada_janela.uma_rodada_janela
só em volta da colônia: o resultado é o mesmo, realização a realização (--conferir), e o custo cai
de 50 a 70 vezes. É isso que torna L = 1601 viável.

Teste 1 — sexto tamanho: o colchete do limiar resiste à próxima duplicação de L?
    b = 1,07: L = 1601, p = 0,350; 0,355; 0,360; 0,365; 0,370   (teto 12000)
              L = 801,  p = 0,355; 0,365                         (teto 6000; completa a grade comum)
    b = 1,29: L = 1601, p = 0,340; 0,345; 0,350; 0,355; 0,360   (teto 12000)
              L = 801,  p = 0,345; 0,355                         (teto 6000)
Teste 2 — o deslocamento em 7/5, confirmação em L = 801 com uma célula fixada de antemão:
    b = 1,367 e 1,45 (lados opostos de 7/5), L = 801, p = 0,20; 0,22; 0,24   (teto 20000)
400 sementes em cada ponto (s = 0 a 399), as mesmas de todo o trabalho.

Uso, na pasta scripts_figuras (a mesma de engine_v2.py):
    python testes_estresse.py --conferir       # ~5-10 min: confere o núcleo novo; rode ANTES
    python testes_estresse.py --teste          # ~1 min: paralelismo e gravação, em L = 101
    python testes_estresse.py --parte 1        # Teste 1 (estimativa: 1 a 3 h com 15 processos)
    python testes_estresse.py --parte 2        # Teste 2 (estimativa: ~1 h)
    python testes_estresse.py                  # as duas partes, a 1 primeiro
    python testes_estresse.py --processos 12   # menos processos (padrão: núcleos - 1)
    python testes_estresse.py --resumo         # só imprime o que já foi gravado

Memória: ~0,3 GB por processo em L = 1601 (15 processos: ~4,5 GB). Retomável: Ctrl+C a qualquer
momento; o mesmo comando continua de onde parou. Saída:
testes_estresse_moore1_eps1e-05_n09/resultados.jsonl, uma linha por realização
(parte, b, L, p, s, alc, frac, t, seg), com alc = 0 travou, 1 alcançou, 2 indeciso.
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
import numpy as np  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import rodada_janela as RJ  # noqa: E402

V = RJ.V
N_SEMENTES = 400
TETO = {1601: 12000, 801: 6000}
TETO_PARTE2 = 20000
PONTOS = {
    1: {1.07: {1601: [0.350, 0.355, 0.360, 0.365, 0.370], 801: [0.355, 0.365]},
        1.29: {1601: [0.340, 0.345, 0.350, 0.355, 0.360], 801: [0.345, 0.355]}},
    2: {1.367: {801: [0.20, 0.22, 0.24]}, 1.45: {801: [0.20, 0.22, 0.24]}},
}
PASTA = os.path.join(AQUI, 'testes_estresse_moore1_eps1e-05_n09')
PASTA_TESTE = os.path.join(AQUI, 'teste_testes_estresse')
NOME = 'resultados.jsonl'
_DIR = None


def _iniciar():
    global _DIR
    _DIR = V.motor.gerar_vizinhanca('moore', 1)
    RJ.uma_rodada_janela(31, 0.3, 1, _DIR, 5)         # compila o núcleo uma vez por processo


def teto(parte, L):
    return TETO_PARTE2 if parte == 2 else TETO[L]


def _tarefa(args):
    parte, b, L, p, s, tmax = args
    V.configurar_motor(b)
    t0 = time.time()
    alc, frac, t = RJ.uma_rodada_janela(L, p, V.SEMENTE_BASE + s, _DIR, tmax)
    return dict(parte=parte, b=b, L=L, p=p, s=s, alc=alc, frac=frac, t=t, seg=round(time.time() - t0, 2))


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


def tarefas(partes, n):
    """Ordem: semente por semente, para que uma rodada interrompida já tenha todos os pontos
    com aproximadamente o mesmo número de sementes."""
    lista = []
    for s in range(n):
        for parte in partes:
            for b in sorted(PONTOS[parte]):
                for L in sorted(PONTOS[parte][b], reverse=True):
                    for p in PONTOS[parte][b][L]:
                        lista.append((parte, b, L, round(p, 4), s))
    return lista


def rodar(partes, n, pasta, nproc, pontos=None, teto_fixo=None):
    global PONTOS
    if pontos is not None:
        PONTOS = pontos
    os.makedirs(pasta, exist_ok=True)
    arq = os.path.join(pasta, NOME)
    feitas = ler(arq)
    todas = tarefas(partes, n)
    falta = [a for a in todas if a not in feitas]
    print(f'[estresse] partes {partes}: {len(todas) - len(falta)} de {len(todas)} realizações já gravadas; '
          f'faltam {len(falta)}; {nproc} processos', flush=True)
    if not falta:
        return arq
    t0 = time.time()
    ctx = multiprocessing.get_context('spawn')
    ex = ProcessPoolExecutor(max_workers=nproc, mp_context=ctx, initializer=_iniciar)
    feitos = 0
    try:
        with open(arq, 'a', encoding='utf-8') as f:
            futs = [ex.submit(_tarefa, a + (teto_fixo or teto(a[0], a[2]),)) for a in falta]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n')
                f.flush()
                feitos += 1
                if feitos % 50 == 0 or feitos == len(falta):
                    dt = time.time() - t0
                    resta = dt / feitos * (len(falta) - feitos)
                    print(f'  {feitos}/{len(falta)}  decorrido {dt / 3600:.2f} h; faltam ~{resta / 3600:.1f} h',
                          flush=True)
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
    print(f"\n  {'parte':>5} {'b':>6} {'L':>5} {'p':>6} | {'n':>4} {'P_alc':>6} | {'indec.':>6} | "
          f"{'decididas depois de t=3000':>26} | {'t máx. (alc.)':>12} {'seg/realiz.':>11}")
    for k in sorted(R):
        rs = R[k]
        a = np.array([r['alc'] for r in rs])
        t = np.array([r['t'] for r in rs])
        tarde = int(((a != 2) & (t > 3000)).sum())
        tmax = int(t[a == 1].max()) if (a == 1).any() else 0
        print(f"  {k[0]:5d} {k[1]:6.3f} {k[2]:5d} {k[3]:6.3f} | {len(rs):4d} {np.mean(a == 1):6.3f} | "
              f"{int((a == 2).sum()):6d} | {tarde:26d} | {tmax:12d} {np.mean([r['seg'] for r in rs]):11.1f}")


# ==============================================================================
# CONFERÊNCIA (rode antes de tudo)
# ==============================================================================
ARQ_CONFERIR = os.path.join(AQUI, 'resultados_verificacao', 'conferir_estresse.txt')


class _Tee:
    """Escreve na tela e num arquivo UTF-8 ao mesmo tempo (o arquivo é o que se devolve)."""
    def __init__(self, arq):
        os.makedirs(os.path.dirname(arq), exist_ok=True)
        self.f = open(arq, 'w', encoding='utf-8')
        self.tela = sys.stdout

    def write(self, s):
        self.tela.write(s)
        self.f.write(s)

    def flush(self):
        self.tela.flush()
        self.f.flush()


def conferir():
    sys.stdout = _Tee(ARQ_CONFERIR)
    import numba
    import platform
    print(f'conferência de testes_estresse.py em {time.strftime("%d/%m/%Y %H:%M")}; Python {platform.python_version()}, '
          f'NumPy {np.__version__}, Numba {numba.__version__}, {os.cpu_count()} núcleos lógicos', flush=True)
    print('1. Núcleo da janela contra os núcleos de engine_v2 (um passo, configurações aleatórias)', flush=True)
    ok1 = RJ.conferir_um_passo(n=3000)
    print('2. Realizações completas: janela contra varredura_limiar_dinamico.uma_rodada (120 realizações)',
          flush=True)
    ok2, _, _ = RJ.conferir()
    print('3. Realizações completas contra os dados JÁ GRAVADOS no seu computador', flush=True)
    _iniciar()
    ok3 = True
    n3 = 0
    casos_v3 = [(1.07, 401, 0.36, range(0, 4)), (1.29, 401, 0.36, range(0, 3)),
                (1.367, 401, 0.22, range(0, 4)), (1.45, 401, 0.22, range(0, 4)),
                (1.633, 201, 0.16, range(0, 4))]
    for b, L, p, sementes in casos_v3:
        arq = os.path.join(V.PASTA, f'resultados_b{b:.4f}.json')
        if not os.path.exists(arq):
            print(f'  [aviso] não achei {arq}; pulando', flush=True)
            continue
        ent = json.load(open(arq, encoding='utf-8'))[f'L{L}_p{p:.4f}']
        V.configurar_motor(b)
        for s in sementes:
            t0 = time.time()
            r = RJ.uma_rodada_janela(L, p, V.SEMENTE_BASE + s, _DIR, V.T_MAX)
            igual = tuple(r) == (ent['alc'][s], ent['frac'][s], ent['t'][s])
            ok3 &= igual
            n3 += 1
            print(f'  b = {b}, L = {L}, p = {p}, semente {s}: {"igual" if igual else "DIFERENTE"} '
                  f'({time.time() - t0:.1f} s)', flush=True)
    arq801 = os.path.join(AQUI, 'limiar_dinamico_L801_moore1_eps1e-05_n09', 'resultados_L801.jsonl')
    if os.path.exists(arq801):
        g = {}
        for l in open(arq801, encoding='utf-8'):
            if l.strip():
                x = json.loads(l)
                g[(x['b'], x['L'], round(x['p'], 4), x['s'])] = x
        for b, p, s in [(1.07, 0.36, 0), (1.07, 0.36, 1), (1.07, 0.37, 0), (1.29, 0.35, 0), (1.29, 0.36, 0),
                        (1.29, 0.36, 1)]:
            x = g.get((b, 801, p, s))
            if x is None:
                continue
            V.configurar_motor(b)
            t0 = time.time()
            r = RJ.uma_rodada_janela(801, p, V.SEMENTE_BASE + s, _DIR, 6000)
            igual = tuple(r) == (x['alc'], x['frac'], x['t'])
            ok3 &= igual
            n3 += 1
            print(f'  b = {b}, L = 801, p = {p}, semente {s}: {"igual" if igual else "DIFERENTE"} '
                  f'({time.time() - t0:.1f} s; na rodada original: {x.get("seg", float("nan")):.0f} s)', flush=True)
    else:
        print(f'  [aviso] não achei {arq801}; pulando L = 801', flush=True)
    tudo = ok1 and ok2 and ok3 and n3 > 0
    print('\nconferência: ' + ('TUDO IGUAL, pode rodar' if tudo else
                               'HÁ DIFERENÇAS (ou faltaram dados): NÃO rode; mande esta saída'), flush=True)
    print(f'(gravado em {ARQ_CONFERIR})', flush=True)
    sys.stdout.f.close()
    sys.stdout = sys.stdout.tela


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
        pontos = {1: {1.07: {101: [0.36]}, 1.29: {101: [0.36]}}, 2: {1.367: {101: [0.22]}, 1.45: {101: [0.22]}}}
        arq = rodar([1, 2], 4, PASTA_TESTE, min(nproc, 4), pontos, teto_fixo=3000)
        resumo(arq)
        ok = True
        for r in ler(arq).values():
            ent = json.load(open(os.path.join(V.PASTA, f"resultados_b{r['b']:.4f}.json"),
                                 encoding='utf-8'))[f"L101_p{r['p']:.4f}"]
            ok &= (r['alc'], r['frac'], r['t']) == (ent['alc'][r['s']], ent['frac'][r['s']], ent['t'][r['s']])
        print('  teste: ' + ('as 16 realizações coincidem com as gravadas' if ok else 'HÁ DIFERENÇAS'))
        return
    partes = [1, 2]
    if '--parte' in args:
        partes = [int(args[args.index('--parte') + 1])]
    arq = rodar(partes, N_SEMENTES, PASTA, nproc)
    resumo(arq)
    print('\npronto. Próximo passo: python analise_testes_estresse.py')


if __name__ == '__main__':
    main()
