"""
teste_nucleacao.py — o critério de nucleação (nove sítios) posto à prova com 5, 9 e 15 sítios.

Pré-registro: PREREGISTRO_teste_nucleacao.md (escrito antes de qualquer realização deste teste).

Refaz realizações da varredura fina da Seção 5.4 (mutacao_v2.py, etapa 'fina'), com as mesmas sementes, e
acompanha a primeira nucleação com três critérios ao mesmo tempo: um aglomerado de cooperadores fora da
colônia que chega a 5, a 9 ou a 15 sítios. A dinâmica é a de mutacao_v2.uma_rodada, passo a passo e com
a mesma sequência de números aleatórios; só a contabilidade dos aglomerados é estendida, e ela não sorteia
nada. Com o critério de 9 sítios, cada realização tem de reproduzir exatamente o alcance, a nucleação e o
nascimento gravados em mutacao_v2_moore1_eps1e-05_n09/fina.jsonl: é a conferência do programa.

Realizações: L = 101, os três b, as quatro taxas, os p de grade_fina.json, sementes s = 0 a 99 (100 das
400), mu_C = mu_D. Cada realização roda como em mutacao_v2.py: até min(20000, max(1000, 30/mu)) passos, ou
até 5000 passos depois do alcance.

    python teste_nucleacao.py --conferir              # 4 realizações, conferidas contra fina.jsonl (minutos)
    python teste_nucleacao.py --processos 15          # tudo (retomável: nada é refeito)
    python teste_nucleacao.py --analise               # lê os resultados e aplica as regras do pré-registro

Saída: teste_nucleacao_moore1_eps1e-05_n09/multi.jsonl (uma linha por realização) e
resultados_verificacao/teste_nucleacao.txt (a análise).
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import collections
import io
import json
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import mutacao_v2 as MV   # noqa: E402

VM, motor = MV.VM, MV.motor
LIMIARES = (5, 9, 15)
L_TESTE, N_SEMENTES = 101, 100
PASTA = os.path.join(AQUI, 'teste_nucleacao_moore1_eps1e-05_n09')
ARQ = os.path.join(PASTA, 'multi.jsonl')
VERIF = os.path.join(AQUI, 'resultados_verificacao')


def uma_rodada_multi(L, p, b, mu, razao_mu, s, t_pos=MV.T_POS):
    """mutacao_v2.uma_rodada com a primeira nucleação acompanhada nos três critérios de LIMIARES"""
    dirs = motor.gerar_vizinhanca('moore', 1)
    VM.configurar_motor(b, mu)
    buffers = (np.zeros((L, L), np.int32), np.zeros(L * L, np.int32), np.zeros(L * L, np.int32),
               np.zeros((L, L), np.int32), np.zeros((L, L), np.int32),
               np.zeros(L * L + 1, np.bool_), np.zeros(L * L + 1, np.bool_), np.zeros(L * L + 1, np.bool_))
    labels, qr, qc, ox, oy, px, py, keep = buffers
    semente = MV.SEMENTE_BASE + s
    np.random.seed(semente)
    grid, _, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
    ativo, ell, ux, uy = motor.construir_substrato(grid, colonia, origem, L, dirs)
    comp = ell >= 0
    alvo = L // 2 - 1
    raio = np.maximum(np.abs(ux), np.abs(uy))
    buraco = (~ativo).astype(np.int16)
    buracos_viz = sum(np.roll(np.roll(buraco, int(d[0]), 0), int(d[1]), 1) for d in dirs)
    rng = np.random.default_rng(MV.SEMENTE_MUTACAO + semente)
    PM = motor.matriz_payoff()
    C, D = motor.INDICE_C, motor.INDICE_D
    di, du = np.zeros((1, 1), np.int32), np.zeros((1, 1))
    mu_c, mu_d = razao_mu * mu, mu
    T = MV.t_max(mu)
    t_alc = -1
    pendentes = sorted(LIMIARES)
    t_nuc = {S: -1 for S in LIMIARES}
    nuc = {S: None for S in LIMIARES}
    MAXK = np.iinfo(np.int64).max
    NN = L * L
    tem = np.zeros((L, L), bool)
    m_t = np.zeros((L, L), np.int64); m_n = np.zeros((L, L), np.int64)
    m_b = np.zeros((L, L), np.int64); m_r = np.zeros((L, L), np.int64); m_c = np.zeros((L, L), np.int64)
    idx = np.arange(NN, dtype=np.int64).reshape(L, L)
    fim = T
    for t in range(1, T + 1):
        _, _, pay = motor.censo_e_payoff_numba(grid, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], dirs)
        prop = motor.escolha_racional_numba(grid, pay, L, 0.0, 0.0, dirs, di, du)
        r = rng.random((L, L))
        mut = ((grid == C) & (r < mu_c)) | ((grid == D) & (r < mu_d))
        grid = np.where(mut, (prop + 1) % motor.NUM_STRATEGIES, prop).astype(np.int32)
        grid[~ativo] = motor.INDICE_BURACO
        eh_c = grid == C
        nlab = motor.rotular_toro(eh_c, L, dirs, labels, qr, qc, ox, oy, px, py)
        colonia = motor.atualizar_colonia(labels, nlab, colonia, L, dirs, keep)
        sel = colonia & comp
        if t_alc < 0 and sel.any() and raio[sel].max() >= alvo:
            t_alc = t
        fora = eh_c & ~colonia
        if pendentes and fora.any():
            lab = np.where(fora, labels, 0)
            chave = np.where(tem & fora, m_t * NN + idx, MAXK)
            mink = np.full(nlab + 1, MAXK, np.int64)
            np.minimum.at(mink, lab.ravel(), chave.ravel())
            tam = np.bincount(lab.ravel(), minlength=nlab + 1)
            hb = np.bincount(lab.ravel(), weights=buracos_viz.ravel(), minlength=nlab + 1)
            uq, prim = np.unique(lab.ravel(), return_index=True)
            pos = np.zeros(nlab + 1, np.int64); pos[uq] = prim
            herda = mink != MAXK
            src = np.where(herda, mink % NN, 0)
            f_t = np.where(herda, m_t.ravel()[src], t)
            f_n = np.where(herda, m_n.ravel()[src], tam)
            f_b = np.where(herda, m_b.ravel()[src], hb.astype(np.int64))
            f_r = np.where(herda, m_r.ravel()[src], pos // L)
            f_c = np.where(herda, m_c.ravel()[src], pos % L)
            tem = fora.copy()
            m_t, m_n, m_b, m_r, m_c = f_t[lab], f_n[lab], f_b[lab], f_r[lab], f_c[lab]
            tam[0] = 0
            k = int(np.argmax(tam))
            for S in list(pendentes):
                if tam[k] >= S:
                    t_nuc[S] = t
                    nuc[S] = dict(t_nasc=int(f_t[k]), n_nasc=int(f_n[k]), buracos_nasc=int(f_b[k]),
                                  r=int(f_r[k]), c=int(f_c[k]), tam=int(tam[k]))
                    pendentes.remove(S)
        elif pendentes:
            tem[:] = False
        if t_alc > 0 and t >= t_alc + t_pos:
            fim = t
            break
    return dict(L=L, p=p, b=b, mu=mu, razao_mu=razao_mu, s=s, t_alc=t_alc, t_fim=fim,
                t_nuc={str(S): t_nuc[S] for S in LIMIARES}, nuc={str(S): nuc[S] for S in LIMIARES})


def _tarefa(args):
    return uma_rodada_multi(*args)


def chave(r):
    return (r['L'], round(r['p'], 4), r['b'], r['mu'], r['razao_mu'], r['s'])


def ler_multi():
    feitas = {}
    if os.path.exists(ARQ):
        for linha in open(ARQ, encoding='utf-8'):
            try:
                r = json.loads(linha)
            except ValueError:
                continue                                   # linha incompleta de uma interrupção
            feitas[chave(r)] = r
    return feitas


def ler_fina():
    arq = os.path.join(MV.PASTA, 'fina.jsonl')
    out = {}
    for linha in open(arq, encoding='utf-8'):
        if linha.strip():
            r = json.loads(linha)
            out[chave(r)] = r
    return out


def tarefas():
    grade = MV.grade_fina()
    return [(L_TESTE, p, b, mu, 1.0, s) for b in MV.B_VALS for p in grade[b] for mu in MV.MU_VALS
            for s in range(N_SEMENTES)]


def confere(r, ref):
    """o critério de 9 sítios contra a realização gravada por mutacao_v2.py"""
    if ref is None:
        return None
    return (r['t_alc'] == ref['t_alc'] and r['t_nuc']['9'] == ref['t_nuc'] and r['nuc']['9'] == ref['nuc'])


def rodar(lista, processos):
    feitas = ler_multi()
    falta = [a for a in lista if (a[0], round(a[1], 4), a[2], a[3], a[4], a[5]) not in feitas]
    random.Random(1).shuffle(falta)
    print(f'{len(falta)} realizações a fazer (de {len(lista)}), {processos} processos', flush=True)
    if not falta:
        return
    os.makedirs(PASTA, exist_ok=True)
    t0 = time.time()
    with open(ARQ, 'a', encoding='utf-8') as f, \
            ProcessPoolExecutor(max_workers=processos, mp_context=multiprocessing.get_context('spawn')) as ex:
        futs = [ex.submit(_tarefa, a) for a in falta]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + '\n')
            if i % 50 == 0 or i == len(falta):
                f.flush()
                dt = time.time() - t0
                print(f'  {i}/{len(falta)}  {dt / 3600:.2f} h; faltam ~{dt / i * (len(falta) - i) / 3600:.1f} h',
                      flush=True)


def conferir():
    """quatro realizações curtas e longas, conferidas contra fina.jsonl"""
    ref = ler_fina()
    grade = MV.grade_fina()
    escolha = [(L_TESTE, grade[1.07][len(grade[1.07]) // 2], 1.07, 3e-2, 1.0, 0),
               (L_TESTE, grade[1.07][len(grade[1.07]) // 2], 1.07, 1e-2, 1.0, 1),
               (L_TESTE, grade[1.45][len(grade[1.45]) // 2], 1.45, 1e-2, 1.0, 2),
               (L_TESTE, grade[1.55][len(grade[1.55]) // 2], 1.55, 3e-2, 1.0, 3)]
    ok = True
    for a in escolha:
        t0 = time.time()
        r = uma_rodada_multi(*a)
        c = confere(r, ref.get((a[0], round(a[1], 4), a[2], a[3], a[4], a[5])))
        ok &= bool(c)
        print(f"  b = {a[2]}, p = {a[1]}, mu = {a[3]}, s = {a[5]}: nucleação (5, 9, 15) = "
              f"{[r['t_nuc'][str(S)] for S in LIMIARES]}; alcance {r['t_alc']}; "
              f"{time.time() - t0:.0f} s; contra fina.jsonl: {'IGUAL' if c else ('sem registro' if c is None else 'DIFERENTE')}",
              flush=True)
    print('  conferência: ' + ('tudo igual; pode rodar o resto' if ok else 'HÁ DIFERENÇAS: não rode o resto; mande esta saída'))


# ==================================================================================== análise
buf = io.StringIO()


def out(s=''):
    print(s, flush=True)
    buf.write(s + '\n')


def antes(r, S):
    tn = r['t_nuc'][str(S)]
    return r['t_alc'] > 0 and (tn < 0 or r['t_alc'] < tn)


def analise():
    M = ler_multi()
    lista = tarefas()
    feitas = [M[k] for k in ((a[0], round(a[1], 4), a[2], a[3], a[4], a[5]) for a in lista) if k in M]
    out('TESTE DO CRITÉRIO DE NUCLEAÇÃO (5, 9 e 15 sítios), L = 101, sementes 0 a 99')
    out('=' * 100)
    out(f'  realizações: {len(feitas)} de {len(lista)}')
    if len(feitas) < len(lista):
        out('  [incompleto: as regras só se aplicam com todas as realizações]')
        return
    ref = ler_fina()
    dif = [r for r in feitas if not confere(r, ref.get(chave(r)))]
    out(f'  reprodução do critério de 9 sítios contra fina.jsonl: '
        + ('IGUAL em todas' if not dif else f'DIFERENTE em {len(dif)}: o teste para aqui; mande esta saída'))
    if dif:
        return
    def incoerente(r, a, c):
        ta, tc = r['t_nuc'][str(a)], r['t_nuc'][str(c)]
        return tc > 0 and (ta < 0 or ta > tc)
    inc = sum(1 for r in feitas if incoerente(r, 5, 9) or incoerente(r, 9, 15))
    out(f'  coerência t_nuc(5) <= t_nuc(9) <= t_nuc(15): ' + ('SIM' if not inc else f'NÃO em {inc}'))
    G = collections.defaultdict(list)
    for r in feitas:
        G[(r['b'], r['mu'])].append(r)
    out('\n1. ALCANCE ANTES DA NUCLEAÇÃO (Figura 5.11): R(S) = fração das realizações que alcançam e o fazem '
        'antes da primeira nucleação')
    out(f'{"b":>6} {"mu":>8} {"alcances":>9} {"R(5)":>7} {"R(9)":>7} {"R(15)":>7} {"nucl.(5)":>9} {"nucl.(9)":>9} {"nucl.(15)":>10}')
    T1, T2 = [], []
    for (b, mu), rs in sorted(G.items()):
        alc = [r for r in rs if r['t_alc'] > 0]
        R = {S: (np.mean([antes(r, S) for r in alc]) if alc else float('nan')) for S in LIMIARES}
        N = {S: np.mean([r['t_nuc'][str(S)] > 0 for r in rs]) for S in LIMIARES}
        out(f'{b:6.2f} {mu:8.0e} {len(alc):9d} ' + ' '.join(f'{R[S]:7.3f}' for S in LIMIARES) + ' ' +
            ' '.join(f'{N[S]:9.3f}' for S in LIMIARES))
        if len(alc) >= 20:
            T1.append((b, mu, max(abs(R[5] - R[9]), abs(R[15] - R[9]))))
            if mu <= 3e-3:
                T2.append(('menores', b, mu, min(R.values())))
            if b == 1.07 and mu == 3e-2:
                T2.append(('3e-2', b, mu, max(R.values())))
    pior = max(T1, key=lambda x: x[2]) if T1 else None
    out('\n  T1 (Figura 5.11): ' + ('ROBUSTA' if pior and pior[2] <= 0.05 else 'SENSÍVEL') +
        (f'; maior |R(S) - R(9)| = {pior[2]:.3f} em b = {pior[0]}, mu = {pior[1]:.0e}' if pior else ''))
    menores = [x for x in T2 if x[0] == 'menores']
    alto = [x for x in T2 if x[0] == '3e-2']
    out('  T2a ("nas duas taxas menores, o alcance é sempre obra da frente"): ' +
        ('DE PÉ' if menores and all(x[3] >= 0.95 for x in menores) else 'NÃO SE SUSTENTA') +
        (f'; menor R = {min(x[3] for x in menores):.3f}' if menores else ''))
    out('  T2b ("em 3e-2, b = 1,07, quase todos os alcances vêm depois de uma nucleação"): ' +
        ('DE PÉ' if alto and all(x[3] <= 0.2 for x in alto) else 'NÃO SE SUSTENTA') +
        (f'; maior R = {alto[0][3]:.3f}' if alto else ''))
    out('\n2. TAMANHO AO NASCER (Tabela 5.24), por critério; só grupos com pelo menos 20 núcleos em todos os critérios')
    out(f'{"b":>6} {"mu":>8} {"S":>3} {"núcleos":>8} {"1":>5} {"2":>5} {"3":>5} {"4":>5} {"5+":>5} {"mais comum":>11}')
    T3 = []
    for (b, mu), rs in sorted(G.items()):
        x = {S: [r['nuc'][str(S)] for r in rs if r['nuc'][str(S)]] for S in LIMIARES}
        if min(len(v) for v in x.values()) < 20:
            continue
        moda = {}
        for S in LIMIARES:
            n = collections.Counter(min(y['n_nasc'], 5) for y in x[S])
            tot = len(x[S])
            moda[S] = max((1, 2, 3, 4, 5), key=lambda k: n.get(k, 0))
            out(f'{b:6.2f} {mu:8.0e} {S:3d} {tot:8d} ' +
                ' '.join(f'{100 * n.get(k, 0) / tot:4.0f}%' for k in (1, 2, 3, 4, 5)) + f' {moda[S]:11d}')
        if moda[9] == 3:
            T3.append((b, mu, moda[5] == 3 and moda[15] == 3))
    out('\n  T3 (Tabela 5.24, o trio como núcleo típico): ' +
        ('ROBUSTA' if T3 and all(x[2] for x in T3) else 'SENSÍVEL') +
        ''.join(f'; muda em b = {b}, mu = {mu:.0e}' for b, mu, ok in T3 if not ok))
    os.makedirs(VERIF, exist_ok=True)
    open(os.path.join(VERIF, 'teste_nucleacao.txt'), 'w', encoding='utf-8').write(buf.getvalue())
    print('\n[gravado] resultados_verificacao/teste_nucleacao.txt')


def main():
    if '--conferir' in sys.argv:
        conferir()
    elif '--analise' in sys.argv:
        analise()
    else:
        n = int(sys.argv[sys.argv.index('--processos') + 1]) if '--processos' in sys.argv else max(1, (os.cpu_count() or 2) - 1)
        rodar(tarefas(), n)
        print('pronto. Agora: python teste_nucleacao.py --analise')


if __name__ == '__main__':
    main()
