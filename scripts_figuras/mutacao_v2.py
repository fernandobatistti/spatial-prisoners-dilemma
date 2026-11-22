"""
Seção 5.4 refeita: o regime de ruído (mutação como erro de cópia), em paralelo e retomável.

    python mutacao_v2.py --conferir    # ~2 min: refaz 4 realizações do experimento antigo e compara
    python mutacao_v2.py               # tudo: varredura grosseira, varredura fina e controle

Erro de cópia: a cada passo, cada sítio adota, com probabilidade mu, a estratégia OPOSTA à que a
regra de imitar o melhor lhe daria (mu_C para sítios hoje cooperadores, mu_D para hoje desertores).

Etapas (todas com b em {1,07; 1,45; 1,55}, mu em {1e-3, 3e-3, 1e-2, 3e-2}, colônia 9 x 9,
epsilon = 1e-5, as mesmas sementes dos outros experimentos):
  grossa   : L = 101, 20 realizações por célula, p de p*_c(mu = 0) até 0,56, passo 0,04;
  fina     : grade de passo 0,02 em torno da fronteira de cada b, escolhida automaticamente a
             partir da grossa e gravada em grade_fina.json; 400 realizações em L = 101 e 100 em
             L = 201;
  controle : b = 1,07, mu_C = 0 (só desertores erram), a grade fina de b = 1,07, L = 101,
             200 realizações.
Cada realização roda até T_max = min(20000, max(1000, 30/mu)) passos, ou até 5000 passos depois
do alcance (a colônia atingir a distância L/2 - 1), o que vier primeiro.

Nucleação: um aglomerado de cooperadores FORA da colônia chega a 9 sítios. Cada aglomerado fora
da colônia é acompanhado por sobreposição de um passo ao seguinte; quando ele aparece sem
antecessor, registra-se o seu nascimento (passo, número de sítios, buracos vizinhos, posição).
Para a primeira nucleação de cada realização grava-se o nascimento do aglomerado que nucleou.

Saída: mutacao_v2_moore1_eps1e-05_n09/{grossa,fina,controle}.jsonl (uma linha por realização)
e grade_fina.json. Pode interromper e rodar de novo: nada é refeito.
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
import varredura_mutacao as VM   # noqa: E402  (motor, configuração do motor e buffers)

motor = VM.motor
B_VALS = [1.07, 1.45, 1.55]
PC_MU0 = {1.07: 0.3559, 1.45: 0.2076, 1.55: 0.1309}    # Tabela 5.1, 400 sementes
MU_VALS = [1e-3, 3e-3, 1e-2, 3e-2]
N_GROSSA, N_FINA, N_CONTROLE = 20, {101: 400, 201: 100}, 200
T_TETO, K_TEMPO, T_POS, INTERVALO, N_CHECK, S_NUCLEO = 20000, 30.0, 5000, 10, 40, 9
SEMENTE_BASE, SEMENTE_MUTACAO = VM.SEMENTE_BASE, VM.SEMENTE_MUTACAO
PASTA = os.path.join(AQUI, 'mutacao_v2_moore1_eps1e-05_n09')
TESTE = '--teste' in sys.argv
if TESTE:                                           # só para conferir que tudo roda
    B_VALS, MU_VALS = [1.07], [1e-2, 3e-2]
    N_GROSSA, N_FINA, N_CONTROLE = 2, {101: 2, 201: 1}, 2
    PASTA = os.path.join(AQUI, 'teste_mutacao_v2')


def t_max(mu):
    return int(min(T_TETO, max(1000, K_TEMPO / mu)))


def uma_rodada(L, p, b, mu, razao_mu, s, t_pos=T_POS):
    """uma realização; devolve um dicionário (ver o cabeçalho)"""
    dirs = motor.gerar_vizinhanca('moore', 1)
    VM.configurar_motor(b, mu)
    buffers = (np.zeros((L, L), np.int32), np.zeros(L * L, np.int32), np.zeros(L * L, np.int32),
               np.zeros((L, L), np.int32), np.zeros((L, L), np.int32),
               np.zeros(L * L + 1, np.bool_), np.zeros(L * L + 1, np.bool_), np.zeros(L * L + 1, np.bool_))
    labels, qr, qc, ox, oy, px, py, keep = buffers
    semente = SEMENTE_BASE + s
    np.random.seed(semente)
    grid, _, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
    ativo, ell, ux, uy = motor.construir_substrato(grid, colonia, origem, L, dirs)
    comp = ell >= 0
    alvo = L // 2 - 1
    raio = np.maximum(np.abs(ux), np.abs(uy))
    n_ativos = max(int(ativo.sum()), 1)
    buraco = (~ativo).astype(np.int16)
    buracos_viz = sum(np.roll(np.roll(buraco, int(d[0]), 0), int(d[1]), 1) for d in dirs)
    rng = np.random.default_rng(SEMENTE_MUTACAO + semente)
    PM = motor.matriz_payoff()
    C, D = motor.INDICE_C, motor.INDICE_D
    di, du = np.zeros((1, 1), np.int32), np.zeros((1, 1))
    mu_c, mu_d = razao_mu * mu, mu
    T = t_max(mu)
    checks = set(np.unique(np.geomspace(INTERVALO, T, N_CHECK).astype(int) // INTERVALO * INTERVALO).tolist())
    t_alc = t_nuc = -1
    nuc = None
    s_rho, s_perc, raio_serie = [], [], []
    MAXK = np.iinfo(np.int64).max
    NN = L * L
    tem = np.zeros((L, L), bool)                       # sítio fora da colônia com nascimento conhecido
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
        # ---- aglomerados fora da colônia: herança do nascimento por sobreposição
        fora = eh_c & ~colonia
        if t_nuc < 0 and fora.any():
            lab = np.where(fora, labels, 0)
            # ancestral mais antigo de cada aglomerado: menor (passo de nascimento, índice do sítio)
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
            if tam[k] >= S_NUCLEO:
                t_nuc = t
                nuc = dict(t_nasc=int(f_t[k]), n_nasc=int(f_n[k]), buracos_nasc=int(f_b[k]),
                           r=int(f_r[k]), c=int(f_c[k]), tam=int(tam[k]))
        elif t_nuc < 0:
            tem[:] = False
        if t % INTERVALO == 0:
            s_rho.append(float(eh_c.sum()) / n_ativos)
            lg = np.unique(labels[eh_c]); lg = lg[lg > 0]
            s_perc.append(float(bool(px[lg].any() or py[lg].any())) if lg.size else 0.0)
            if t in checks:
                raio_serie.append([t, float(raio[sel].max()) / alvo if sel.any() else 0.0])
        if t_alc > 0 and t >= t_alc + t_pos:
            fim = t
            break
    n = len(s_rho)
    j0, j1 = int(0.8 * n), int(0.6 * n)
    return dict(L=L, p=p, b=b, mu=mu, razao_mu=razao_mu, s=s, t_alc=t_alc, t_nuc=t_nuc, t_fim=fim,
                rho_est=float(np.mean(s_rho[j0:])) if n else None,
                rho_ant=float(np.mean(s_rho[j1:j0])) if j0 > j1 else None,
                perc=float(np.mean(s_perc[j0:])) if n else None,
                raio_serie=raio_serie, nuc=nuc)


def _tarefa(args):
    etapa, L, p, b, mu, razao, s = args
    r = uma_rodada(L, p, b, mu, razao, s)
    r['etapa'] = etapa
    return r


def chave(r):
    return (r['etapa'], r['L'], round(r['p'], 4), r['b'], r['mu'], r['razao_mu'], r['s'])


def ler(etapa):
    arq = os.path.join(PASTA, f'{etapa}.jsonl')
    feitas = {}
    if os.path.exists(arq):
        for linha in open(arq, encoding='utf-8'):
            if linha.strip():
                r = json.loads(linha); feitas[chave(r)] = r
    return feitas


def rodar(etapa, tarefas):
    feitas = ler(etapa)
    falta = [a for a in tarefas if (a[0], a[1], round(a[2], 4), a[3], a[4], a[5], a[6]) not in feitas]
    random.Random(1).shuffle(falta)                 # mistura, para a previsão de tempo valer
    print(f'[{etapa}] {len(falta)} realizações a fazer (de {len(tarefas)})', flush=True)
    if not falta:
        return
    os.makedirs(PASTA, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(PASTA, f'{etapa}.jsonl'), 'a', encoding='utf-8') as f, \
            ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1),
                                mp_context=multiprocessing.get_context('spawn')) as ex:
        futs = [ex.submit(_tarefa, a) for a in falta]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + '\n')
            if i % 50 == 0 or i == len(falta):
                f.flush()
                dt = time.time() - t0
                print(f'  [{etapa}] {i}/{len(falta)}  {dt / 3600:.2f} h; faltam ~{dt / i * (len(falta) - i) / 3600:.1f} h',
                      flush=True)


def grade_grossa(b):
    p0 = np.ceil(PC_MU0[b] / 0.04) * 0.04
    return [round(x, 2) for x in np.arange(p0, 0.56 + 1e-9, 0.04)]


def grade_fina():
    arq = os.path.join(PASTA, 'grade_fina.json')
    if os.path.exists(arq):
        return {float(k): v for k, v in json.load(open(arq)).items()}
    g = ler('grossa')
    grade = {}
    for b in B_VALS:
        lo, hi = [], []
        for mu in MU_VALS:
            P = {}
            for r in g.values():
                if r['b'] == b and r['mu'] == mu:
                    P.setdefault(round(r['p'], 4), []).append(r['t_alc'] > 0)
            ps = sorted(P)
            Pm = [np.mean(P[x]) for x in ps]
            if max(Pm) < 0.5:
                continue                              # nesta taxa não há alcance: não define a janela
            lo.append(max([x for x, v in zip(ps, Pm) if v >= 0.9], default=ps[0]))
            hi.append(min([x for x, v in zip(ps, Pm) if v <= 0.1], default=ps[-1]))
        a, z = (min(lo) - 0.02, max(hi) + 0.02) if lo else (PC_MU0[b], 0.56)
        a = max(a, round(PC_MU0[b], 2)); z = min(z, 0.58)
        grade[b] = [round(x, 2) for x in np.arange(round(a, 2), z + 1e-9, 0.02)]
    json.dump({str(k): v for k, v in grade.items()}, open(arq, 'w'), indent=1)
    return grade


def conferir():
    """refaz 4 realizações do experimento antigo (mesmas sementes, janela de 2000 passos) e compara"""
    antigo = VM.carregar(1.07, 1e-2)
    ent = antigo.get('L101_p0.4200')
    if not ent:
        print('  não achei os dados antigos de b = 1,07, mu = 1e-2, p = 0,42; pule a conferência'); return
    ok = True
    for s in range(4):
        r = uma_rodada(101, 0.42, 1.07, 1e-2, 1.0, s, t_pos=2000)
        igual = (r['t_alc'] == ent['t_esc'][s] and r['t_nuc'] == ent['t_nuc'][s])
        ok &= igual
        print(f'  semente {s}: antigo (alcance {ent["t_esc"][s]}, nucleação {ent["t_nuc"][s]})  '
              f'novo ({r["t_alc"]}, {r["t_nuc"]})  {"igual" if igual else "DIFERENTE"}', flush=True)
    print('  conferência: ' + ('tudo igual' if ok else 'HÁ DIFERENÇAS (não rode o resto; me avise)'))


def main():
    t_grossa = [('grossa', 101, p, b, mu, 1.0, s) for b in B_VALS for p in grade_grossa(b)
                for mu in MU_VALS for s in range(N_GROSSA)]
    rodar('grossa', t_grossa)
    grade = grade_fina()
    print('  grade fina:', {b: f'{v[0]} a {v[-1]} ({len(v)} valores)' for b, v in grade.items()}, flush=True)
    t_fina = [('fina', L, p, b, mu, 1.0, s) for b in B_VALS for p in grade[b] for mu in MU_VALS
              for L in (101, 201) for s in range(N_FINA[L])]
    t_ctrl = [('controle', 101, p, B_VALS[0], mu, 0.0, s) for p in grade[B_VALS[0]] for mu in MU_VALS
              for s in range(N_CONTROLE)]
    rodar('fina', t_fina)
    rodar('controle', t_ctrl)
    for etapa in ('grossa', 'fina', 'controle'):
        print(f'  {etapa}: {len(ler(etapa))} realizações gravadas')
    print('pronto.')


if __name__ == '__main__':
    if '--conferir' in sys.argv:
        conferir()
    else:
        main()
