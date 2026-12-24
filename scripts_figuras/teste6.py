"""
teste6.py — Teste 6: o destino das realizações que o teto deixou indecisas e as 13 600 de L = 3201 refeitas por outro
algoritmo. As previsões e as regras de decisão foram escritas antes, em PREREGISTRO_teste6.md. Só simula; a análise é
analise_teste6.py.

  Parte A   as realizações gravadas como indecisas nos seis valores de b com sete tamanhos, em todos os L, refeitas por
            dinamica_local.py, que decide por ciclos locais, com teto de 100 000 passos;
  Parte B   as outras realizações de L = 3201, que o motor decidiu, refeitas do mesmo modo. Têm de dar o mesmo desfecho e, nas
            que alcançam a borda, o mesmo território e o mesmo instante. O ganho é o alcance máximo de cada uma, que o motor não
            gravou.
São os mesmos substratos (semente 2000 + s) e a mesma colônia inicial de sempre.

Uso, em Latex/scripts_figuras/:
    python teste6.py --teste              um minuto: confere a instalação com realizações já gravadas; não grava nada
    python teste6.py                      as duas partes, com todos os processadores menos um
    python teste6.py --processos 15
    python teste6.py --fatia 1/2          metade do trabalho; a outra metade, em outra máquina, com --fatia 2/2
    python teste6.py --resumo             quanto falta, sem mostrar nenhum desfecho
Retomável: Ctrl+C e o mesmo comando continua de onde parou. Memória: até 1 GB por processo em L = 3201.
Saída: teste6_moore1_eps1e-05_n09/resultados.jsonl (ou resultados_1de2.jsonl), uma linha por realização. Não altera nenhum
arquivo existente.
"""
import argparse
import collections
import glob
import json
import os
import signal
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

os.environ.setdefault('NUMBA_NUM_THREADS', '1')

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import dinamica_local as DL  # noqa: E402

PASTA = os.path.join(AQUI, 'teste6_moore1_eps1e-05_n09')
TETO = 100000


def tarefas():
    """[(parte, b, L, p, s, (desfecho, território, instante, teto) gravados)], as mais caras primeiro em cada parte."""
    import analise_teste5 as AT5
    D, _ = AT5.carregar(com_t5=True)
    lista = []
    for b in AT5.BS:
        for L in D[b]:
            for p, e in D[b][L].items():
                for s, a in enumerate(e['alc']):
                    if a == 2 or L == 3201:
                        lista.append(('A' if a == 2 else 'B', b, int(L), float(p), s,
                                      (int(a), float(e['frac'][s]), int(e['t'][s]), int(e['teto']))))
    lista.sort(key=lambda x: (x[0], x[1] != 1.633, -x[2], -x[5][1], x[3], x[4]))
    return lista


def _iniciar():
    """Nos processos de trabalho, o Ctrl+C fica só com o principal, que os encerra."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _faz(x):
    parte, b, L, p, s, antes = x
    ini = time.time()
    y = DL.realizacao(L, p, s, b, TETO)
    return dict(parte=parte, b=b, L=L, p=p, s=s, antes=antes, **y, seg=round(time.time() - ini, 2))


def difere(r):
    """Uma realização que o motor decidiu e que sai diferente aqui: outro desfecho, ou, num alcance, outro território ou
    instante."""
    a = r['antes']
    return a[0] != 2 and (a[0] != r['alc'] or (a[0] == 1 and (a[1], a[2]) != (r['frac'], r['t'])))


def ler():
    """{(b, L, p, s): linha} de todos os arquivos da pasta. Uma linha cortada por uma interrupção é ignorada e refeita."""
    d = {}
    for arquivo in sorted(glob.glob(os.path.join(PASTA, 'resultados*.jsonl'))):
        for linha in open(arquivo, encoding='utf-8'):
            try:
                r = json.loads(linha)
                d[(r['b'], r['L'], r['p'], r['s'])] = r
            except (ValueError, KeyError):
                pass
    return d


def resumo(T, feitas):
    for parte in 'AB':
        c = [x for x in T if x[0] == parte]
        k = sum(x[1:5] in feitas for x in c)
        print(f'  Parte {parte}: {k} de {len(c)} feitas' + (' (completa)' if k == len(c) else ''))
    print(f"  realizações que o motor decidiu e que saíram diferentes: {sum(difere(r) for r in feitas.values())}")


def teste(n_proc):
    """Refaz 44 realizações de L = 201 e 401 já gravadas e cronometra duas de L = 3201 com sementes fora das 400."""
    DL.compila()
    alvo = []
    for arquivo in sorted(glob.glob(os.path.join(DL.GRAVADAS, 'resultados_b*.json'))):
        d = json.load(open(arquivo, encoding='utf-8'))
        b = float(os.path.basename(arquivo)[len('resultados_b'):-len('.json')])
        for L in (201, 401):
            v = sorted((v for k, v in d.items() if k.startswith('L') and v['L'] == L), key=lambda v: abs(sum(v['alc']) - 200))[0]
            alvo += [('T', b, L, v['p'], s, (v['alc'][s], v['frac'][s], v['t'][s], 3000)) for s in (0, 1)]
    with ProcessPoolExecutor(n_proc) as ex:
        R = list(ex.map(_faz, alvo))
    ruins = [r for r in R if difere(r)]
    print(f'{len(R) - len(ruins)} de {len(R)} iguais às gravadas')
    for b, p in ((1.55, 0.1375), (1.29, 0.345)):
        r = _faz(('T', b, 3201, p, 1000, (2, 0, 0, 0)))
        print(f'  L = 3201, b = {b}, p = {p}, semente 1000 (fora das 400): {r["seg"]} s')
    print('INSTALAÇÃO CONFERE' if not ruins else f'HÁ DIFERENÇAS: não rode; mande esta saída\n{ruins}')


def main():
    a = argparse.ArgumentParser(description='Teste 6 (ver o começo do arquivo e PREREGISTRO_teste6.md).')
    a.add_argument('--teste', action='store_true')
    a.add_argument('--resumo', action='store_true')
    a.add_argument('--fatia', default='1/1', help='i/n: a fatia i de n, para dividir entre máquinas')
    a.add_argument('--processos', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = a.parse_args()
    if a.teste:
        return teste(a.processos)
    T, feitas = tarefas(), ler()
    if a.resumo:
        return resumo(T, feitas)
    i, n = (int(x) for x in a.fatia.split('/'))
    if not 1 <= i <= n:
        sys.exit('--fatia i/n, com i de 1 a n')
    faltam = [x for x in T[i - 1::n] if x[1:5] not in feitas]
    c = collections.Counter(x[0] for x in faltam)
    print(f"{len(T)} realizações no teste; nesta fatia ({a.fatia}) faltam {c['A']} da Parte A e {c['B']} da B; "
          f'{a.processos} processos', flush=True)
    if not faltam:
        return resumo(T, feitas)
    DL.compila()
    os.makedirs(PASTA, exist_ok=True)
    ini, ultimo, ruins, feitos = time.time(), time.time(), 0, collections.Counter()
    saida = os.path.join(PASTA, 'resultados.jsonl' if n == 1 else f'resultados_{i}de{n}.jsonl')
    cortada = os.path.exists(saida) and os.path.getsize(saida) and open(saida, 'rb').read()[-1:] != b'\n'
    ex = ProcessPoolExecutor(a.processos, initializer=_iniciar)
    try:
        with open(saida, 'a', encoding='utf-8', newline='\n') as f:
            if cortada:                       # a última linha ficou pela metade numa interrupção: a próxima começa em outra
                f.write('\n')
            pendentes = {ex.submit(_faz, x) for x in faltam}
            while pendentes:                  # o tempo curto deixa o Ctrl+C ser atendido e o andamento, aparecer
                prontas, pendentes = wait(pendentes, timeout=5, return_when=FIRST_COMPLETED)
                for x in prontas:
                    r = x.result()
                    f.write(json.dumps(r) + '\n')
                    feitos[r['parte']] += 1
                    if difere(r):
                        ruins += 1
                        print(f'  DIFERENTE do motor: {r}', flush=True)
                f.flush()
                if time.time() - ultimo > 120 or not pendentes:
                    ultimo = time.time()
                    print(f"  {(time.time() - ini) / 60:6.1f} min: {feitos['A']} de {c['A']} da Parte A, {feitos['B']} de "
                          f"{c['B']} da B; diferentes do motor: {ruins}", flush=True)
    except KeyboardInterrupt:
        print('\n[interrompido] O que terminou está gravado; o mesmo comando continua de onde parou.', flush=True)
        for q in list((ex._processes or {}).values()):
            q.terminate()
        ex.shutdown(wait=False, cancel_futures=True)
        sys.exit(1)
    ex.shutdown()
    print('Fatia completa. ' + ('Agora: python analise_teste6.py' if n == 1 else 'Junte os arquivos resultados_*.jsonl na mesma '
                                                                                 'pasta e rode python analise_teste6.py'))


if __name__ == '__main__':
    main()
