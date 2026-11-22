"""
Experimento A (limiar dinâmico) com 400 sementes em TODOS os tamanhos de rede, em paralelo.

    python limiar_400_paralelo.py --conferir   # ~1 min: refaz sementes já gravadas e confere
    python limiar_400_paralelo.py              # completa as sementes que faltam (horas; retomável)

Usa exatamente a realização de varredura_limiar_dinamico.py (função uma_rodada, mesmo motor,
mesmas grades de p, mesma SEMENTE_BASE, mesmo T_MAX) e grava nos MESMOS arquivos
limiar_dinamico_v3_moore1_eps1e-05_n09/resultados_b*.json, acrescentando às listas de cada ponto
as sementes que faltam até 400, na ordem das sementes. As sementes já gravadas não são tocadas.

Antes: N = 400, 200, 100 e 50 em L = 51, 101, 201 e 401. Depois: 400 em todos.

Paralelismo: um processo por núcleo (menos um), cada um com o Numba em uma thread. Cada
realização terminada vai para um arquivo de retomada (limiar_400_retomada.csv, na pasta dos
dados); quando um ponto (b, L, p) fica completo, ele é passado ao JSON, em ordem. Pode
interromper (fechar a janela) a qualquer momento: rodando de novo, nada é refeito.
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import csv
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import varredura_limiar_dinamico as V   # noqa: E402

ALVO = 400
RETOMADA = os.path.join(V.PASTA, 'limiar_400_retomada.csv')
_DIR = None


def realizacao(args):
    global _DIR
    b, L, p, s = args
    if _DIR is None:
        _DIR = V.motor.gerar_vizinhanca('moore', 1)
    V.configurar_motor(b)
    c, fr, t = V.uma_rodada(L, p, V.SEMENTE_BASE + s, _DIR)
    return b, L, p, s, c, fr, t


def chave(L, p):
    return f"L{L}_p{p:.4f}"


def ler_retomada():
    feitas = {}
    if os.path.exists(RETOMADA):
        with open(RETOMADA, encoding='utf-8') as f:
            for r in csv.reader(f, delimiter=';'):
                if r and r[0] != 'b':
                    feitas[(float(r[0]), int(r[1]), float(r[2]), int(r[3]))] = (int(r[4]), float(r[5]), int(r[6]))
    return feitas


def consolidar(b, dados, feitas):
    """Passa ao JSON as sementes da retomada que continuam a sequência de cada ponto."""
    mudou = False
    for L in V.TAMANHOS:
        for p in V.grade_p(b):
            k = chave(L, p)
            ent = dados.get(k, dict(L=L, p=p, alc=[], frac=[], t=[]))
            s = len(ent['alc'])
            while s < ALVO and (b, L, round(p, 4), s) in feitas:
                c, fr, t = feitas[(b, L, round(p, 4), s)]
                ent['alc'].append(c); ent['frac'].append(fr); ent['t'].append(t)
                s += 1; mudou = True
            if ent['alc']:
                dados[k] = V.resumir(ent)
    return mudou


def conferir():
    """Refaz, em paralelo, 4 sementes já gravadas em alguns pontos e compara com o JSON."""
    alvo = []
    for b in (1.07, 1.45, 1.633):
        dados = V.carregar(b)
        for L in (51, 101, 201, 401):
            p = V.grade_p(b)[len(V.grade_p(b)) // 2]
            ent = dados[chave(L, p)]
            for s in range(4):
                alvo.append(((b, L, p, s), (ent['alc'][s], ent['frac'][s], ent['t'][s])))
    ok = True
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1), mp_context=ctx) as ex:
        res = list(ex.map(realizacao, [a for a, _ in alvo]))
    for (args, gravado), r in zip(alvo, res):
        igual = tuple(r[4:]) == tuple(gravado)
        ok &= igual
        if not igual:
            print(f'  DIFERENTE: b={args[0]} L={args[1]} p={args[2]} semente {args[3]}: {gravado} x {r[4:]}')
    print('  conferência: ' + ('tudo igual' if ok else 'HÁ DIFERENÇAS (não rode o resto; me avise)'))
    return ok


def main():
    feitas = ler_retomada()
    tarefas = []
    for b in V.B_VALS:
        dados = V.carregar(b)
        if consolidar(b, dados, feitas):
            V.gravar(b, dados)
        for L in V.TAMANHOS:
            for p in V.grade_p(b):
                n = len(dados.get(chave(L, p), {}).get('alc', []))
                for s in range(n, ALVO):
                    if (b, L, round(p, 4), s) not in feitas:
                        tarefas.append((b, L, p, s))
    tarefas.sort(key=lambda a: -a[1])            # as redes grandes primeiro
    total = len(tarefas)
    print(f'{total} realizações a fazer ({sum(1 for a in tarefas if a[1] == 401)} em L = 401)', flush=True)
    if total:
        nproc = max(1, (os.cpu_count() or 2) - 1)
        ctx = multiprocessing.get_context('spawn')
        novo = not os.path.exists(RETOMADA)
        t0 = time.time()
        with open(RETOMADA, 'a', newline='', encoding='utf-8') as f, \
                ProcessPoolExecutor(max_workers=nproc, mp_context=ctx) as ex:
            w = csv.writer(f, delimiter=';')
            if novo:
                w.writerow(['b', 'L', 'p', 's', 'codigo', 'frac', 't'])
            futs = [ex.submit(realizacao, a) for a in tarefas]
            for i, fu in enumerate(as_completed(futs), 1):
                b, L, p, s, c, fr, t = fu.result()
                w.writerow([b, L, f'{p:.4f}', s, c, fr, t])
                if i % 200 == 0 or i == total:
                    f.flush()
                    dt = time.time() - t0
                    print(f'  {i}/{total}  {dt / 3600:.2f} h; faltam ~{dt / i * (total - i) / 3600:.1f} h', flush=True)
    # passa tudo ao JSON e refaz a estimativa de cada b, como o script original
    feitas = ler_retomada()
    for b in V.B_VALS:
        dados = V.carregar(b)
        consolidar(b, dados, feitas)
        completo = all(len(dados[chave(L, p)]['alc']) >= ALVO for L in V.TAMANHOS for p in V.grade_p(b))
        if completo:
            dados['_limiar'] = V.estimar_limiar(dados)
        V.gravar(b, dados)
        n = {L: min(len(dados[chave(L, p)]['alc']) for p in V.grade_p(b)) for L in V.TAMANHOS}
        print(f'  b = {b}: sementes por ponto {n}' + ('' if completo else '  (INCOMPLETO)'))
    print('pronto.')


if __name__ == '__main__':
    if '--conferir' in sys.argv:
        conferir()
    else:
        main()
