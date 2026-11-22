"""
Validação ampliada do Capítulo 4, rodando o próprio motor (engine_v2.py).

    python validacao_ampliada.py                 # tudo, na ordem abaixo
    python validacao_ampliada.py validacao b170  # só algumas partes
    python validacao_ampliada.py --teste         # tudo, com poucas sementes (uns 2 min), para conferir
    python validacao_ampliada.py tamanho         # só a parte nova (rodada 23)

Partes:
    conferencia   reproduz 5 sementes da validação antiga (dados/resumo_validacao.csv) em
                  b = 1,07, 1,65 e 1,708: confere que este programa e o antigo dão o mesmo rho
    validacao     Figura 4.1 com 300 sementes por b (eram 30): L = 100, metade cooperadores,
                  2000 passos, epsilon = 1e-4, sem mutação, os mesmos 12 valores de b
    b170          b = 1,70 e 1,708, com 1000 sementes, partindo de 50 % e de 90 % de cooperadores
    tabela42      Tabela 4.2 com 100 sementes por célula (era 1): 10 %, 50 % e 90 % de
                  cooperadores, os sete b da Figura 9.2 do livro, 300 passos
    tamanho       efeito de tamanho finito: b = 1,55 e 1,65, L = 50, 100, 200 e 400, 300 sementes
                  em cada L, metade de cooperadores, 2000 passos; grava também a flutuação
                  temporal de rho_C nos 500 passos finais (rho_dp)
    caminhante    o caminhante de 10 cooperadores em b = 1,45 a 1,70: conserva os 10? quanto anda?
    balistico     controle sem buracos (Seção 4.4): uma colônia 9 x 9, b = 1,07, L = 201,
                  pelo executar_simulacao do motor, com todas as colunas do CSV
    equivalencia  núcleos do motor contra nucleo_numpy.py, bit a bit (L = 31 e 41, mutação 0,
                  1e-3 e 2e-2, 300 passos), e os três avisos de checar_parametros()

Toda a dinâmica é a do motor: as partes de sementes usam as funções compiladas dele
(inicializar_universo, censo_e_payoff_numba, escolha_racional_numba), exatamente como
varredura_limiar_dinamico.py; a parte "balistico" chama executar_simulacao() inteiro.
Detecção de ciclos de qualquer período por assinatura do estado (blake2b), como nas varreduras.

As partes de sementes rodam em paralelo (um processo por núcleo) e gravam cada realização
assim que termina: se o programa for interrompido, basta rodar de novo, e ele continua de onde
parou. Saída: a pasta validacao_ampliada/, ao lado deste arquivo.

Condição inicial aleatória: a do motor (engine_v2.inicializar_universo), que começa com todos
os sítios cooperadores e sorteia, sem reposição, round(N (1 - f)) desertores, de modo que a
fração inicial de cooperadores é f, quaisquer que sejam ESTRATEGIA_MAR e ESTRATEGIA_INVASOR. É a
mesma da validação antiga (conferida na parte "conferencia").
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')     # um núcleo por processo; o paralelismo é entre processos

import csv
import hashlib
import sys
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import engine_v2 as M                                # noqa: E402

SAIDA = os.path.join(AQUI, 'validacao_ampliada')
TESTE = '--teste' in sys.argv
EPS = 1e-4
L_VAL = 100
B_VAL = [1.07, 1.155, 1.183, 1.225, 1.29, 1.367, 1.45, 1.55, 1.633, 1.65, 1.708, 1.875]
B_LIVRO = [1.10, 1.15, 1.24, 1.35, 1.55, 1.65, 1.70]
CAMPOS = ['parte', 'b', 'frac_C', 'semente', 'L', 'T', 'rho_medio', 'rho_final', 'n_C_final',
          'periodo', 't_ciclo', 'mudaram_ultimo', 'rho_dp']


# ------------------------------------------------------------------------------ uma realização
def configurar(b, eps=EPS):
    M.TIPO_VIZINHANCA, M.PROFUNDIDADE_VIZINHANCA, M.TOPOLOGIA_TABULEIRO = 'moore', 1, 'toroide'
    M.ESTRATEGIA_MAR, M.ESTRATEGIA_INVASOR = M.INDICE_C, M.INDICE_D
    M.CONFIG_INVASORES, M.CONFIG_BURACOS = [], []
    M.PROPORCAO_RANDOM_BURACOS = 0.0
    M.TAXA_MUTACAO_C = M.TAXA_MUTACAO_D = 0.0
    M.K_FERMI, M.PROBABILIDADE_ATUALIZACAO = 0.0, 1.0
    M.EPSILON_P, M.b = eps, b


def _hash(g):
    return hashlib.blake2b(g.astype(np.int8).tobytes(), digest_size=16).digest()


def realizacao(args):
    """Uma semente com condição inicial aleatória. Devolve a linha do CSV."""
    parte, b, frac_C, semente, L, T, janela = args
    configurar(b)
    np.random.seed(semente)
    grid, _, _, _ = M.inicializar_universo(L, p_buracos=0.0, p_coop=frac_C)
    viz = M.gerar_vizinhanca('moore', 1)
    PM = M.matriz_payoff()
    di, du = np.zeros((1, 1), np.int32), np.zeros((1, 1))
    rho = [float((grid == M.INDICE_C).mean())]
    vistos = {_hash(grid): 0}
    periodo, t_ciclo, mud = 0, T, 0
    for t in range(1, T + 1):
        _, _, pay = M.censo_e_payoff_numba(grid, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], viz)
        novo = M.escolha_racional_numba(grid, pay, L, 0.0, 0.0, viz, di, du)
        mud = int((novo != grid).sum())
        grid = novo
        rho.append(float((grid == M.INDICE_C).mean()))
        h = _hash(grid)
        if h in vistos:                                   # ciclo: o resto da série o repete
            periodo, t_ciclo = t - vistos[h], t
            ciclo = rho[-periodo:]
            while len(rho) < T + 1:
                rho.append(ciclo[(len(rho) - t - 1) % periodo])
            break
        vistos[h] = t
    return dict(parte=parte, b=b, frac_C=frac_C, semente=semente, L=L, T=T,
                rho_medio=float(np.mean(rho[-janela:])), rho_final=rho[-1],
                rho_dp=float(np.std(rho[-janela:])),
                n_C_final=int((grid == M.INDICE_C).sum()), periodo=periodo, t_ciclo=t_ciclo,
                mudaram_ultimo=mud)


def rodar_lote(nome, tarefas):
    """Roda as tarefas em paralelo, gravando cada linha; pula as que já estão no CSV."""
    os.makedirs(SAIDA, exist_ok=True)
    arq = os.path.join(SAIDA, f'{nome}.csv')
    feitas = set()
    campos = CAMPOS
    if os.path.exists(arq):
        with open(arq, encoding='utf-8') as f:
            leitor = csv.DictReader(f, delimiter=';')
            campos = leitor.fieldnames or CAMPOS       # um CSV antigo continua com as suas colunas
            for r in leitor:
                feitas.add((float(r['b']), float(r['frac_C']), int(r['semente']), int(r['L'])))
    pend = [a for a in tarefas if (a[1], a[2], a[3], a[4]) not in feitas]
    print(f'\n{nome}: {len(tarefas)} realizações, {len(feitas)} já feitas, {len(pend)} a fazer', flush=True)
    if not pend:
        return arq
    novo = not os.path.exists(arq)
    t0 = time.time()
    with open(arq, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=campos, delimiter=';', extrasaction='ignore')
        if novo:
            w.writeheader()
        n_proc = max(1, (os.cpu_count() or 2) - 1)
        ctx = multiprocessing.get_context('spawn')       # o mesmo modo do Windows
        with ProcessPoolExecutor(max_workers=n_proc, mp_context=ctx) as ex:
            futs = [ex.submit(realizacao, a) for a in pend]
            for i, fu in enumerate(as_completed(futs), 1):
                w.writerow(fu.result())
                if i % 50 == 0 or i == len(pend):
                    f.flush()
                    dt = time.time() - t0
                    print(f'  {i}/{len(pend)}  ({dt / 60:.1f} min; faltam ~{dt / i * (len(pend) - i) / 60:.0f} min)',
                          flush=True)
    return arq


# ------------------------------------------------------------------------------ as partes
def conferencia():
    import pandas as pd
    d = pd.read_csv(os.path.join(AQUI, 'dados', 'resumo_validacao.csv'), sep=';')
    linhas, ok = [], True
    for b in (1.07, 1.65, 1.708):
        s = d[d.b.round(3) == round(b, 3)].head(5)
        for _, r in s.iterrows():
            res = realizacao(('conferencia', b, 0.5, int(r.semente), 100, 2000, 500))
            igual = abs(res['rho_medio'] - r.rho_medio) < 1e-9
            ok &= igual
            linhas.append(f"b = {b}  semente {int(r.semente)}:  antigo {r.rho_medio:.6f}  agora "
                          f"{res['rho_medio']:.6f}  {'igual' if igual else 'DIFERENTE'}")
    linhas.append('tudo igual' if ok else 'HÁ DIFERENÇAS')
    _gravar_txt('conferencia.txt', linhas)


def validacao():
    n = 6 if TESTE else 300
    rodar_lote('validacao_300', [('validacao', b, 0.5, s, L_VAL, 2000, 500) for b in B_VAL
                                 for s in range(1, n + 1)])


def b170():
    n = 6 if TESTE else 1000
    rodar_lote('b170_1000', [('b170', b, f, s, L_VAL, 2000, 500) for b in (1.70, 1.708)
                             for f in (0.5, 0.9) for s in range(1, n + 1)])


def tabela42():
    n = 4 if TESTE else 100
    rodar_lote('tabela42_100', [('tabela42', b, f, s, L_VAL, 300, 100) for f in (0.1, 0.5, 0.9)
                                for b in B_LIVRO for s in range(1, n + 1)])


def tamanho():
    n = 4 if TESTE else 300
    Ls = (50, 100) if TESTE else (50, 100, 200, 400)
    tarefas = [('tamanho', b, 0.5, s, L, 2000, 500) for L in Ls for b in (1.55, 1.65)
               for s in range(1, n + 1)]
    tarefas.sort(key=lambda a: -a[4])              # as redes grandes primeiro: o paralelismo rende mais
    rodar_lote('tamanho_300', tarefas)


def caminhante():
    """O caminhante do livro (Fig. 9.8) numa rede 60 x 60 de desertores, 200 passos."""
    L, T = 60, 200
    r, c = 40, 28
    cel = [(r + i, c + j) for i in (0, 1) for j in range(4)] + [(r + 2, c + 3), (r + 3, c + 3)]
    linhas = []
    viz = M.gerar_vizinhanca('moore', 1)
    di, du = np.zeros((1, 1), np.int32), np.zeros((1, 1))
    for b in (1.45, 1.52, 1.55, 1.58, 1.62, 1.65, 1.70):
        configurar(b)
        PM = M.matriz_payoff()
        g = np.full((L, L), M.INDICE_D, np.int32)
        for rr, cc in cel:
            g[rr, cc] = M.INDICE_C
        estados = [g.copy()]
        nC = [10]
        for t in range(T):
            _, _, pay = M.censo_e_payoff_numba(g, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], viz)
            g = M.escolha_racional_numba(g, pay, L, 0.0, 0.0, viz, di, du)
            estados.append(g.copy())
            nC.append(int((g == M.INDICE_C).sum()))
        conserva = all(x == 10 for x in nC)
        desloc = None
        if conserva:                      # deslocamento entre t = 100 e t = 102: estado t+2 = estado t transladado?
            for dr in range(-3, 4):
                for dc in range(-3, 4):
                    if np.array_equal(np.roll(np.roll(estados[100], dr, 0), dc, 1), estados[102]):
                        desloc = (dr, dc)
        linhas.append(f'b = {b}: cooperadores entre t = 0 e {T}: mínimo {min(nC)}, máximo {max(nC)}; '
                      f'conserva os 10: {conserva}; translação a cada 2 passos (linhas, colunas): {desloc}')
    _gravar_txt('caminhante.txt', linhas)


def balistico():
    L, n0, b = 201, 9, 1.07
    M.TAMANHOS_REDE, M.CONFIG_SEMENTES, M.STEPS = [L], [1], (L - n0) // 2
    configurar(b)
    M.ESTRATEGIA_MAR, M.ESTRATEGIA_INVASOR = M.INDICE_D, M.INDICE_C
    M.CONFIG_INVASORES = [{'tipo': 'cartesiano', 'x': 0, 'y': 0, 'tamanho': n0}]
    M.PROPORCAO_RANDOM_COOPERADORES = 0.0
    M.CONTINUAR_SIMULACAO, M.PARADA_ANTECIPADA = False, True
    M.GERAR_FRAMES, M.GERAR_MAPA_QUIMICO, M.VALIDACAO = False, False, False
    M.SALVAR_ESTADOS_EM = []
    M.PASTA_SAIDA = os.path.join(SAIDA, 'balistico')
    M.executar_simulacao()
    print(f"  -> {os.path.join(M.PASTA_SAIDA, M.nome_experimento(), 'data', f'L_{L}', 'log_semente_1.csv')}")


def equivalencia():
    from nucleo_numpy import passo_racional
    linhas = []
    viz = M.gerar_vizinhanca('moore', 1)
    di, du = np.zeros((1, 1), np.int32), np.zeros((1, 1))
    tudo_ok = True
    for L in (31, 41):
        for mu in (0.0, 1e-3, 2e-2):
            for b in (1.15, 1.45, 1.65):
                configurar(b)
                PM = M.matriz_payoff()
                np.random.seed(7)
                g_m, _, _, _ = M.inicializar_universo(L, p_buracos=0.0, p_coop=0.5)
                g_n = g_m.copy()
                diferentes = 0
                for t in range(300):
                    rnd = np.random.rand(L, L)
                    _, _, pay = M.censo_e_payoff_numba(g_m, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], viz)
                    prop = M.escolha_racional_numba(g_m, pay, L, 0.0, 0.0, viz, di, du)
                    mut = ((g_m == M.INDICE_C) | (g_m == M.INDICE_D)) & (rnd < mu)
                    g_m = np.where(mut, (prop + 1) % 2, prop).astype(np.int32)
                    prop_n = passo_racional(g_n, 1.0, 0.0, b, EPS)[0]
                    mut_n = ((g_n == 0) | (g_n == 1)) & (rnd < mu)
                    g_n = np.where(mut_n, (prop_n + 1) % 2, prop_n).astype(np.int32)
                    if not np.array_equal(g_m, g_n):
                        diferentes += 1
                tudo_ok &= diferentes == 0
                linhas.append(f'L = {L}, mu = {mu:g}, b = {b}: 300 passos, estados diferentes em {diferentes}')
    linhas.append('núcleos idênticos bit a bit' if tudo_ok else 'HÁ DIFERENÇAS ENTRE OS NÚCLEOS')
    casos = [('b sobre um limiar (b = 1,2)', dict(b=1.2, eps=1e-4, p=0.3), 'PONTO DE TRANSIÇÃO'),
             ('epsilon grande demais (0,05)', dict(b=1.07, eps=0.05, p=0.3), 'grande demais'),
             ('p de von Neumann com Moore (0,407254)', dict(b=1.07, eps=1e-4, p=0.407254), 'NÃO é crítico'),
             ('controle sem nenhum aviso esperado', dict(b=1.07, eps=1e-4, p=0.3), None)]
    for nome, c, chave in casos:
        configurar(c['b'], c['eps'])
        M.PROPORCAO_RANDOM_BURACOS = c['p']
        av = M.checar_parametros()
        ok = (not av) if chave is None else any(chave in a for a in av)
        linhas.append(f'aviso — {nome}: {"OK" if ok else "FALHOU"} ({len(av)} aviso(s))')
    _gravar_txt('equivalencia.txt', linhas)


def _gravar_txt(nome, linhas):
    os.makedirs(SAIDA, exist_ok=True)
    for l in linhas:
        print('  ' + l)
    with open(os.path.join(SAIDA, nome), 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')


PARTES = {'conferencia': conferencia, 'validacao': validacao, 'b170': b170, 'tabela42': tabela42,
          'tamanho': tamanho, 'caminhante': caminhante, 'balistico': balistico,
          'equivalencia': equivalencia}

if __name__ == '__main__':
    if TESTE:
        SAIDA = os.path.join(AQUI, 'validacao_ampliada_teste')
    pedidas = [a for a in sys.argv[1:] if not a.startswith('--')] or list(PARTES)
    t0 = time.time()
    for p in pedidas:
        print(f'\n=== {p}', flush=True)
        PARTES[p]()
    print(f'\npronto em {(time.time() - t0) / 60:.1f} min. Saída: {SAIDA}')
