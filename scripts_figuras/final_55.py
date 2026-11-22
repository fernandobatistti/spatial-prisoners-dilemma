"""
Último pacote de simulação: a Seção 5.5 refeita e o teste decisivo de H3. Paralelo e retomável.

    python final_55.py --conferir    # ~3 min: refaz 3 realizações do evento raro antigo e compara
    python final_55.py               # as três partes, em sequência

Parte A (evento raro, mutação única): uma mutação D -> C por vez, num candidato de fronteira
sorteado, esperando a frente reancorar entre uma e outra (evento_raro.uma_rodada), até o alcance
ou até o teto de mutações (600 em L = 101, 2000 em L = 201). Células:
    b = 1,07: p = 0,40, 0,42, 0,44, 0,46;  b = 1,45: p = 0,36, 0,38, 0,40, 0,42;
    b = 1,55: p = 0,16, 0,18, 0,20;  400 realizações em L = 101 e 100 em L = 201.
Parte B (teste decisivo de H3): o protocolo da Seção 5.4 (mutacao_v2.uma_rodada) em
    mu = 3e-4 e 1e-4, L = 101, 200 realizações, nas oito células em que a maioria alcança em
    mu = 1e-3 (b = 1,07: 0,40, 0,42, 0,44; b = 1,45: 0,36, 0,38, 0,40; b = 1,55: 0,16, 0,18);
    até T = 30/mu passos ou até 500 passos depois do alcance (só o instante do alcance importa).
Parte C (tamanho): o evento raro em L = 401, em b = 1,07, p = 0,44 e b = 1,45, p = 0,38,
    30 realizações, teto de 300 mutações (para phi e tau_a, que não precisam do alcance).
Todas usam as mesmas sementes da Seção 5.4 (semente 2000 + s), para comparação semente a semente.

Saída: final_55_moore1_eps1e-05_n09/{A_evento_raro,B_decisivo,C_tamanho}.jsonl
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import json
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import evento_raro as ER      # noqa: E402
import mutacao_v2 as MV       # noqa: E402

CEL_A = {1.07: [0.40, 0.42, 0.44, 0.46], 1.45: [0.36, 0.38, 0.40, 0.42], 1.55: [0.16, 0.18, 0.20]}
N_A = {101: 400, 201: 100}
CEL_B = {1.07: [0.40, 0.42, 0.44], 1.45: [0.36, 0.38, 0.40], 1.55: [0.16, 0.18]}
MU_B, N_B, T_POS_B = [3e-4, 1e-4], 200, 500
CEL_C, N_C, TETO_C = [(1.07, 0.44), (1.45, 0.38)], 30, 300
PASTA = os.path.join(AQUI, 'final_55_moore1_eps1e-05_n09')
if '--teste' in sys.argv:
    CEL_A, N_A = {1.07: [0.42]}, {101: 2, 201: 1}
    CEL_B, MU_B, N_B = {1.07: [0.42]}, [1e-3], 2
    CEL_C, N_C, TETO_C = [(1.07, 0.44)], 1, 5
    PASTA = os.path.join(AQUI, 'teste_final_55')
_DIR = None


def _tarefa(args):
    global _DIR
    parte, L, p, b, mu, s = args
    if parte in ('A', 'C'):
        if _DIR is None:
            _DIR = ER.motor.gerar_vizinhanca('moore', 1)
        ER.configurar_motor(b)
        if L not in ER.N_EVENTOS:
            ER.N_EVENTOS[L] = TETO_C                  # só a parte C usa L = 401
        r = ER.uma_rodada(L, p, b, ER.SEMENTE_BASE + s, _DIR)
        r['n_alc'] = r.pop('n_esc')                   # alcance: a colônia atinge L/2 - 1
    else:
        MV.T_TETO = 10 ** 7                           # T = 30/mu, sem o teto de 20 000 da Seção 5.4
        r = MV.uma_rodada(L, p, b, mu, 1.0, s, t_pos=T_POS_B)
    r.update(parte=parte, L=L, p=p, b=b, mu=mu, s=s)
    return r


def chave(a):
    return (a[0], a[1], round(a[2], 4), a[3], a[4], a[5])


def ler(nome):
    arq = os.path.join(PASTA, nome + '.jsonl')
    feitas = set()
    if os.path.exists(arq):
        for linha in open(arq, encoding='utf-8'):
            if linha.strip():
                r = json.loads(linha)
                feitas.add((r['parte'], r['L'], round(r['p'], 4), r['b'], r['mu'], r['s']))
    return feitas


def rodar(nome, tarefas):
    feitas = ler(nome)
    falta = [a for a in tarefas if chave(a) not in feitas]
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
            if i % 25 == 0 or i == len(falta):
                f.flush()
                dt = time.time() - t0
                print(f'  [{nome}] {i}/{len(falta)}  {dt / 3600:.2f} h; faltam ~{dt / i * (len(falta) - i) / 3600:.1f} h',
                      flush=True)


def conferir():
    """refaz 3 realizações do evento raro antigo (b = 1,07, p = 0,42, L = 101) e compara"""
    arq = ER.arquivo(1.07)
    antigo = json.load(open(arq)).get('L101_p0.4200') if os.path.exists(arq) else None
    if not antigo:
        print('  não achei os dados antigos do evento raro; pule a conferência'); return
    ok = True
    for s in range(3):
        r = _tarefa(('A', 101, 0.42, 1.07, 0.0, s))
        g = antigo['rodadas'][s]
        igual = (r['n_alc'] == g['n_esc'] and len(r['eventos']) == len(g['eventos'])
                 and r['eventos'] == g['eventos'])
        ok &= igual
        print(f'  semente {s}: antigo {g["n_esc"]} mutações até o alcance, novo {r["n_alc"]}  '
              f'{"igual" if igual else "DIFERENTE"}', flush=True)
    print('  conferência: ' + ('tudo igual' if ok else 'HÁ DIFERENÇAS (não rode o resto; me avise)'))


def main():
    tA = [('A', L, p, b, 0.0, s) for b, ps in CEL_A.items() for p in ps for L in (101, 201)
          for s in range(N_A[L])]
    tB = [('B', 101, p, b, mu, s) for b, ps in CEL_B.items() for p in ps for mu in MU_B for s in range(N_B)]
    tC = [('C', 401, p, b, 0.0, s) for b, p in CEL_C for s in range(N_C)]
    rodar('A_evento_raro', tA)
    rodar('B_decisivo', tB)
    rodar('C_tamanho', tC)
    for nome in ('A_evento_raro', 'B_decisivo', 'C_tamanho'):
        print(f'  {nome}: {len(ler(nome))} realizações gravadas')
    print('pronto.')


if __name__ == '__main__':
    if '--conferir' in sys.argv:
        conferir()
    else:
        main()
