"""
testes_degraus.py — Teste 4: os tamanhos L = 801 e 1601 nos degraus depois de 4/3 e de 3/2, com as
regras de decisão fixadas antes de rodar (PREREGISTRO_teste4.md, 08/12/2026). Só simula; a análise é
analise_testes_degraus.py.

Por quê: até aqui, só o primeiro degrau (b = 1,07 e 1,29, abaixo de 4/3) foi simulado em L = 801 e
1601. Os outros dois degraus com invasão, 4/3 < b < 3/2 (b = 1,367 e 1,45) e 3/2 < b < 5/3 (b = 1,55
e 1,633), têm só os quatro tamanhos da Tabela 5.1 (L = 51 a 401, teto de 3000 passos). Acima de 5/3
não há invasão nem sem buracos (b = 1,70): não há limiar a medir.

Cada realização é a de varredura_limiar_dinamico.uma_rodada (mesmo substrato, mesmas sementes
2000 + s, colônia 9 x 9, mesmos testes de parada), calculada na janela de rodada_janela.py, com teto de
20 000 passos na Parte A e de 12 000 na Parte B, e com o estado anotado também em t = 3000, 6000 e
12 000 ("marcos", os menores que o teto): o desfecho e o território que a rodada teria com esses tetos.
Assim a análise usa os tetos proporcionais a L das Tabelas 5.1 e 5.8 (3000 em L = 401, 6000 em 801,
12 000 em 1601) e mede, à parte, quanto o horizonte de tempo pesa em L = 801.

Pontos (400 sementes cada, s = 0 a 399; passo 0,01):
  Parte A  L = 801:  b = 1,367 e 1,45: p = 0,17 a 0,25;  b = 1,55: 0,08 a 0,18;  b = 1,633: 0,09 a 0,19;
                     e o controle acima de 5/3, b = 1,70 em p = 0; 0,1 e 0,2 (os p da Tabela 5.1)
           L = 401:  os p dessas grades que faltam na grade de passo 0,02 da Tabela 5.1, para o
                     cruzamento do território entre 401 e 801 (os de passo 0,02 já existem)
  Parte B  L = 1601: a grade sai da Parte A pela regra fixada no pré-registro (de 0,01 abaixo do
                     cruzamento (401, 801) a 0,01 acima de p_1/2(801), passo 0,01, no mínimo 5 pontos);
                     analise_testes_degraus.py a grava em resultados_verificacao/grade_1601_teste4.json
                     quando a Parte A termina, junto com as previsões para L = 1601

Uso, na pasta scripts_figuras (a mesma de engine_v2.py e rodada_janela.py):
    python testes_degraus.py --conferir      # ~5 min: confere os marcos; rode ANTES
    python testes_degraus.py --teste         # ~1 min
    python testes_degraus.py                 # Parte A (estimativa: 1 a 3 h com 15 processos)
    python analise_testes_degraus.py         # análise da Parte A; fixa a grade e as previsões de 1601
    python testes_degraus.py --parte B       # Parte B (estimativa: 4 a 10 h com 15 processos)
    python testes_degraus.py --processos 12  # combina com as opções acima
    python testes_degraus.py --resumo
Retomável (Ctrl+C e o mesmo comando). Memória: ~0,3 GB por processo, também em L = 1601.
Saída: testes_degraus_moore1_eps1e-05_n09/resultados.jsonl, uma linha por realização:
(parte, b, L, p, s, alc, frac, t, teto, marcos, seg), com marcos = {"3000": [alc, frac], "6000": [...],
...}; alc = 0 travou, 1 alcançou, 2 indeciso (no marco: ainda indecisa naquele instante).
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
motor = V.motor
N_SEMENTES = 400
TETO = {'A': 20000, 'B': 12000, 'T': 3000}     # Parte B: 12 000, o teto da Tabela 5.8 em L = 1601
MARCOS = (3000, 6000, 12000)


def _grade(a, b):
    return [round(a + 0.01 * i, 2) for i in range(int(round((b - a) / 0.01)) + 1)]


GRADE_801 = {1.367: _grade(0.17, 0.25), 1.45: _grade(0.17, 0.25),
             1.55: _grade(0.08, 0.18), 1.633: _grade(0.09, 0.19),
             1.70: [0.0, 0.1, 0.2]}                       # controle acima de 5/3
# L = 401: só os p de GRADE_801 que não estão na grade de passo 0,02 da Tabela 5.1
GRADE_401 = {b: [p for p in g if round(p * 100) % 2 == 1] for b, g in GRADE_801.items()}
PONTOS = {'A': {b: {801: GRADE_801[b], 401: GRADE_401[b]} for b in GRADE_801}}
ARQ_GRADE_B = os.path.join(AQUI, 'resultados_verificacao', 'grade_1601_teste4.json')
PASTA = os.path.join(AQUI, 'testes_degraus_moore1_eps1e-05_n09')
PASTA_TESTE = os.path.join(AQUI, 'teste_testes_degraus')
NOME = 'resultados.jsonl'
_DIR = None


# ==============================================================================
# A REALIZAÇÃO COM MARCOS
# ==============================================================================
def uma_rodada_marcos(L, p, semente, directions, t_max=20000, marcos=MARCOS):
    """O laço de rodada_janela.uma_rodada_janela (núcleo fundido, mesma ordem dos testes de parada),
    anotando em cada marco m < t_max o que uma_rodada_janela devolveria com t_max = m: se a rodada já
    terminou até m, o desfecho final; se não, (2, território em t = m).
    Devolve (codigo, fracao, t, {m: [codigo_m, fracao_m]})."""
    marcos = sorted(m for m in marcos if m < t_max)
    conjunto = set(marcos)
    np.random.seed(semente)
    grid, paredes, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
    ativo, ell, ux, uy = motor.construir_substrato(grid, colonia, origem, L, directions)
    comp = ell >= 0
    n_comp = max(int(comp.sum()), 1)
    borda = comp & (np.maximum(np.abs(ux), np.abs(uy)) >= L // 2 - 1)
    PM = motor.matriz_payoff()
    R, S, T, P = PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1]
    inv = motor.ESTRATEGIA_INVASOR
    di = np.zeros((1, 1), np.int32)
    du = np.zeros((1, 1))
    g8 = grid.astype(np.int8)
    del grid, ell, ux, uy, ativo

    def fracao():
        return round(float(((g8 == inv) & comp).sum()) / n_comp, 6)

    reg = {}
    rs, cs = np.nonzero(g8 == inv)
    if len(rs) == 0:        # colônia inicial toda coberta por buracos (não acontece com 9 x 9)
        fim = (0, 0.0, 1) if t_max >= 1 else (2, 0.0, 0)
        return fim + ({m: [fim[0], fim[1]] for m in marcos},)
    caixa = RJ._caixa(rs, cs)
    vistos = {RJ._impressao(g8, *caixa)}
    res = 'indeciso'
    t = 0
    for t in range(1, t_max + 1):
        r0, r1, c0, c1 = caixa
        if r0 >= 2 and c0 >= 2 and r1 <= L - 3 and c1 <= L - 3:
            n_x, alc, nr0, nr1, nc0, nc1 = RJ._passo_fundido(g8, L, r0, r1, c0, c1, R, S, T, P, comp, borda)
            if alc:
                res = 'alcancou'
                break
            if n_x == 0:
                res = 'travou'
                break
            caixa = (nr0, nr1, nc0, nc1)
        else:
            # caixa encostada na borda da rede: o passo da rede inteira, como em uma_rodada_janela
            g32 = g8.astype(np.int32)
            _, _, pay = motor.censo_e_payoff_numba(g32, L, R, S, T, P, directions)
            g8 = motor.escolha_racional_numba(g32, pay, L, 0.0, 0.0, directions, di, du).astype(np.int8)
            rs, cs = np.nonzero(g8 == inv)
            dentro = comp[rs, cs]
            xr, xc = rs[dentro], cs[dentro]
            if len(xr) and borda[xr, xc].any():
                res = 'alcancou'
                break
            if len(xr) == 0:
                res = 'travou'
                break
            caixa = RJ._caixa(rs, cs)
            if caixa[0] == 0 or caixa[2] == 0 or caixa[1] == L - 1 or caixa[3] == L - 1:
                raise RuntimeError('caixa da colônia atravessou a borda da rede sem alcance')
        hsh = RJ._impressao(g8, *caixa)
        if hsh in vistos:
            res = 'travou'
            break
        vistos.add(hsh)
        if t in conjunto:
            reg[t] = [2, fracao()]            # ainda indecisa neste marco
    codigo = {'travou': 0, 'alcancou': 1, 'indeciso': 2}[res]
    fr = fracao()
    for m in marcos:
        if m not in reg:                      # decidida até m (inclusive em t = m)
            reg[m] = [codigo, fr]
    return codigo, fr, t, reg


# ==============================================================================
# RODADA EM PARALELO
# ==============================================================================
def _iniciar():
    global _DIR
    _DIR = motor.gerar_vizinhanca('moore', 1)
    RJ.uma_rodada_janela(31, 0.3, 1, _DIR, 5)


def _tarefa(args):
    parte, b, L, p, s, tmax = args
    V.configurar_motor(b)
    t0 = time.time()
    alc, frac, t, reg = uma_rodada_marcos(L, p, V.SEMENTE_BASE + s, _DIR, tmax)
    return dict(parte=parte, b=b, L=L, p=p, s=s, alc=alc, frac=frac, t=t, teto=tmax,
                marcos={str(m): v for m, v in sorted(reg.items())}, seg=round(time.time() - t0, 2))


def chave(r):
    return (r['b'], r['L'], round(r['p'], 4), r['s'])


def ler(arq):
    feitas = {}
    if os.path.exists(arq):
        for linha in open(arq, encoding='utf-8'):
            if linha.strip():
                r = json.loads(linha)
                feitas[chave(r)] = r
    return feitas


def tarefas(partes, pontos, n):
    """Parte por parte; dentro de cada parte, semente por semente (uma rodada interrompida deixa
    sementes completas em todos os pontos)."""
    lista = []
    for parte in partes:
        for s in range(n):
            for b in sorted(pontos[parte]):
                for L in sorted(pontos[parte][b], reverse=True):
                    for p in pontos[parte][b][L]:
                        lista.append((parte, b, L, round(p, 4), s))
    return lista


def rodar(partes, pontos, n, pasta, nproc):
    os.makedirs(pasta, exist_ok=True)
    arq = os.path.join(pasta, NOME)
    feitas = ler(arq)
    todas = tarefas(partes, pontos, n)
    falta = [a for a in todas if a[1:] not in feitas]
    print(f'[degraus] parte {"+".join(partes)}: {len(todas) - len(falta)} de {len(todas)} realizações já '
          f'gravadas; faltam {len(falta)}; {nproc} processos', flush=True)
    if not falta:
        return arq
    t0 = time.time()
    ctx = multiprocessing.get_context('spawn')
    ex = ProcessPoolExecutor(max_workers=nproc, mp_context=ctx, initializer=_iniciar)
    feitos = 0
    try:
        with open(arq, 'a', encoding='utf-8') as f:
            futs = [ex.submit(_tarefa, a + (TETO[a[0]],)) for a in falta]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n')
                f.flush()
                feitos += 1
                if feitos % 200 == 0 or feitos == len(falta):
                    dt = time.time() - t0
                    print(f'  {feitos}/{len(falta)}  decorrido {dt / 3600:.2f} h; faltam ~'
                          f'{dt / feitos * (len(falta) - feitos) / 3600:.1f} h', flush=True)
    except KeyboardInterrupt:
        print('\n[interrompido] O que terminou está gravado; rode o mesmo comando para continuar.', flush=True)
        ex.shutdown(wait=False, cancel_futures=True)
        sys.exit(1)
    ex.shutdown()
    return arq


def no_teto(r, m):
    """(alc, frac) da realização r com teto m; None se r rodou com teto menor e seguia indecisa."""
    if m == r['teto']:
        return r['alc'], r['frac']
    if m < r['teto']:
        return tuple(r['marcos'][str(m)])
    return (r['alc'], r['frac']) if r['alc'] != 2 else None


def resumo(arq):
    if not os.path.exists(arq):
        print(f'[resumo] nada gravado ainda em {arq}')
        return
    R = collections.defaultdict(list)
    for r in ler(arq).values():
        R[(r['b'], r['L'], round(r['p'], 4))].append(r)
    print(f"\n  {'b':>6} {'L':>5} {'p':>5} | {'n':>4} | {'P_alc com teto 3000 / 6000 / 12000 / 20000':>43} | "
          f"{'indecisas em 6000 e no fim':>26} | {'seg/realiz.':>11}")
    for k in sorted(R):
        rs = R[k]
        pa = []
        for m in MARCOS + (20000,):
            v = [no_teto(r, m) for r in rs]
            pa.append(np.mean([x[0] == 1 for x in v]) if all(x is not None for x in v) else np.nan)
        u6 = sum(no_teto(r, 6000)[0] == 2 for r in rs) if all(r['teto'] >= 6000 for r in rs) else -1
        u20 = sum(r['alc'] == 2 for r in rs)
        print(f"  {k[0]:6.3f} {k[1]:5d} {k[2]:5.2f} | {len(rs):4d} | "
              + '  '.join('       -' if not np.isfinite(x) else f'{x:8.3f}' for x in pa).rjust(43)
              + f" | {u6:11d} {u20:13d} | {np.mean([r['seg'] for r in rs]):11.1f}")


# ==============================================================================
# CONFERÊNCIA (rode antes de tudo)
# ==============================================================================
ARQ_CONFERIR = os.path.join(AQUI, 'resultados_verificacao', 'conferir_degraus.txt')


class _Tee:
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
    print(f'conferência de testes_degraus.py em {time.strftime("%d/%m/%Y %H:%M")}; Python '
          f'{platform.python_version()}, NumPy {np.__version__}, Numba {numba.__version__}', flush=True)
    _iniciar()
    ok = True
    # 1a. marcos contra a rede inteira (varredura_limiar_dinamico.uma_rodada) com T_MAX = marco
    print('1. Marcos contra as funções de referência, com o teto igual ao marco', flush=True)
    n1 = ig1 = 0
    t_max_orig = V.T_MAX
    for b, L, p, sementes in [(1.633, 101, 0.16, range(4)), (1.45, 51, 0.22, range(4))]:
        V.configurar_motor(b)
        for s in sementes:
            fim = uma_rodada_marcos(L, p, V.SEMENTE_BASE + s, _DIR, 2000, (300, 1000))
            refs = {}
            for m in (300, 1000, 2000):
                V.T_MAX = m
                refs[m] = V.uma_rodada(L, p, V.SEMENTE_BASE + s, _DIR)
            V.T_MAX = t_max_orig
            igual = tuple(fim[:3]) == tuple(refs[2000])
            igual &= all(tuple(fim[3][m]) == tuple(refs[m][:2]) for m in (300, 1000))
            n1 += 1
            ig1 += igual
            if not igual:
                print(f'  DIFERENTE (rede inteira): b = {b}, L = {L}, p = {p}, semente {s}: {fim} | {refs}', flush=True)
    # 1b. marcos contra rodada_janela.uma_rodada_janela com t_max = marco (mais casos, mais longos)
    casos = [(1.367, 101, 0.20), (1.45, 101, 0.20), (1.55, 101, 0.12), (1.633, 101, 0.14),
             (1.45, 201, 0.22), (1.633, 201, 0.15), (1.07, 101, 0.36)]
    for b, L, p in casos:
        V.configurar_motor(b)
        for s in range(6):
            fim = uma_rodada_marcos(L, p, V.SEMENTE_BASE + s, _DIR, 4000, (50, 300, 1000, 3000))
            refs = {m: RJ.uma_rodada_janela(L, p, V.SEMENTE_BASE + s, _DIR, m) for m in (50, 300, 1000, 3000, 4000)}
            igual = tuple(fim[:3]) == tuple(refs[4000])
            igual &= all(tuple(fim[3][m]) == tuple(refs[m][:2]) for m in (50, 300, 1000, 3000))
            n1 += 1
            ig1 += igual
            if not igual:
                print(f'  DIFERENTE (janela): b = {b}, L = {L}, p = {p}, semente {s}: {fim} | {refs}', flush=True)
    print(f'  {ig1} de {n1} realizações com desfecho final e marcos iguais', flush=True)
    ok &= ig1 == n1
    # 2. o marco de 3000 contra os dados gravados da Tabela 5.1 (teto de 3000 passos)
    print('2. Marco t = 3000 contra os dados JÁ GRAVADOS da Tabela 5.1 (teto de 3000 passos)', flush=True)
    n2 = 0
    for b, L, p, sementes in [(1.367, 401, 0.20, range(3)), (1.45, 401, 0.22, range(3)),
                              (1.55, 401, 0.12, range(3)), (1.633, 401, 0.16, range(3)),
                              (1.633, 201, 0.16, range(3, 6))]:
        arq = os.path.join(V.PASTA, f'resultados_b{b:.4f}.json')
        if not os.path.exists(arq):
            print(f'  [aviso] não achei {arq}; pulando', flush=True)
            continue
        ent = json.load(open(arq, encoding='utf-8'))[f'L{L}_p{p:.4f}']
        V.configurar_motor(b)
        for s in sementes:
            t0 = time.time()
            fim = uma_rodada_marcos(L, p, V.SEMENTE_BASE + s, _DIR, 6000, (3000,))
            c3, f3 = fim[3][3000]
            t3 = fim[2] if c3 != 2 else 3000
            igual = (c3, f3, t3) == (ent['alc'][s], ent['frac'][s], ent['t'][s])
            ok &= igual
            n2 += 1
            print(f'  b = {b}, L = {L}, p = {p}, semente {s}: {"igual" if igual else "DIFERENTE"} '
                  f'({time.time() - t0:.1f} s)', flush=True)
    # 3. o desfecho final contra o Teste 2 (L = 801, teto 20 000)
    print('3. Desfecho final contra o Teste 2 já gravado (L = 801, teto de 20 000 passos)', flush=True)
    arq2 = os.path.join(AQUI, 'testes_estresse_moore1_eps1e-05_n09', 'resultados.jsonl')
    n3 = 0
    if os.path.exists(arq2):
        g = {}
        for linha in open(arq2, encoding='utf-8'):
            if linha.strip():
                x = json.loads(linha)
                if x.get('parte') == 2:
                    g[(x['b'], round(x['p'], 4), x['s'])] = x
        for b, p, s in [(1.367, 0.22, 0), (1.367, 0.20, 1), (1.45, 0.22, 2), (1.45, 0.24, 0)]:
            x = g.get((b, p, s))
            if x is None:
                continue
            V.configurar_motor(b)
            t0 = time.time()
            fim = uma_rodada_marcos(801, p, V.SEMENTE_BASE + s, _DIR, 20000)
            igual = tuple(fim[:3]) == (x['alc'], x['frac'], x['t'])
            ok &= igual
            n3 += 1
            print(f'  b = {b}, L = 801, p = {p}, semente {s}: {"igual" if igual else "DIFERENTE"} '
                  f'({time.time() - t0:.1f} s; no Teste 2: {x.get("seg", float("nan")):.0f} s)', flush=True)
    else:
        print(f'  [aviso] não achei {arq2}; pulando', flush=True)
    # 4. tempo em L = 1601 (sementes FORA do teste: 3000 e 3001), para a estimativa da Parte B
    print('4. Tempo de duas realizações em L = 1601 (sementes 3000 e 3001, fora do teste; só o tempo)', flush=True)
    V.configurar_motor(1.633)
    for semente in (3000, 3001):
        t0 = time.time()
        uma_rodada_marcos(1601, 0.15, semente, _DIR, TETO['B'], (3000, 6000))
        print(f'  {time.time() - t0:.0f} s', flush=True)
    tudo = ok and n2 > 0 and n3 > 0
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
        pontos = {'T': {1.45: {101: [0.20, 0.22]}, 1.633: {101: [0.14]}}}
        arq = rodar(['T'], pontos, 4, PASTA_TESTE, min(nproc, 4))
        resumo(arq)
        ok = True
        for r in ler(arq).values():
            ent = json.load(open(os.path.join(V.PASTA, f"resultados_b{r['b']:.4f}.json"),
                                 encoding='utf-8'))[f"L101_p{r['p']:.4f}"]
            ok &= (r['alc'], r['frac'], r['t']) == (ent['alc'][r['s']], ent['frac'][r['s']], ent['t'][r['s']])
        print('  teste: ' + ('as 12 realizações coincidem com as gravadas' if ok else 'HÁ DIFERENÇAS'))
        return
    partes = ['A']
    if '--parte' in args:
        partes = [args[args.index('--parte') + 1].upper()]
        if partes[0] not in ('A', 'B'):
            sys.exit('[ERRO] use --parte A ou --parte B')
    if partes == ['B']:
        if not os.path.exists(ARQ_GRADE_B):
            sys.exit(f'[ERRO] não achei {ARQ_GRADE_B}. A grade de L = 1601 sai da Parte A: termine a Parte A e '
                     'rode python analise_testes_degraus.py antes.')
        g = json.load(open(ARQ_GRADE_B, encoding='utf-8'))
        PONTOS['B'] = {float(b): {1601: [round(p, 2) for p in ps]} for b, ps in g['grade'].items()}
        print(f"[degraus] grade de L = 1601 fixada em {g['gravado_em']}: "
              + '; '.join(f"b = {b}: {ps[0]:.2f} a {ps[-1]:.2f}" for b, ps in g['grade'].items()), flush=True)
    arq = rodar(partes, PONTOS, N_SEMENTES, PASTA, nproc)
    resumo(arq)
    print('\npronto. Próximo passo: python analise_testes_degraus.py')


if __name__ == '__main__':
    main()
