"""
teste7.py — Teste 7: a frente que passou de r = 800 chega a r = 1599? L = 3201, com sementes novas. As previsões e as regras de
decisão foram escritas antes, em PREREGISTRO_teste7.md. Só simula; a análise é analise_teste7.py.

Em cada um dos seis valores de b com sete tamanhos, três frações de buracos em volta da estimativa de ponto, com 400 realizações
em cada uma: s = 400 a 799 (semente 2000 + s), que nenhum outro experimento usou em L = 3201. A dinâmica é a de dinamica_local.py,
que decide por ciclos locais, com teto de 100 000 passos, e o que interessa é o alcance máximo de cada realização.

Uso, em Latex/scripts_figuras/:
    python teste7.py --teste              menos de um minuto: confere a instalação com realizações já gravadas; não grava nada
    python teste7.py                      as 7200 realizações, com todos os processadores menos um
    python teste7.py --processos 15
    python teste7.py --resumo             quanto falta, sem mostrar nenhum desfecho
Retomável: Ctrl+C e o mesmo comando continua de onde parou. Memória: cada processo reserva até 0,9 GB. Se faltar, o programa
recomeça sozinho as que estavam em andamento, com um processo a menos; o que já terminou está gravado.
Saída: teste7_moore1_eps1e-05_n09/resultados.jsonl, uma linha por realização. Não altera nenhum arquivo existente.
Escrito com o Claude Opus 5.6.
"""
import argparse
import collections
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

os.environ.setdefault('NUMBA_NUM_THREADS', '1')

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import dinamica_local as DL  # noqa: E402
import teste6 as T6  # noqa: E402  (só as funções que fazem uma realização e encerram os processos)

PASTA = os.path.join(AQUI, 'teste7_moore1_eps1e-05_n09')
SAIDA = os.path.join(PASTA, 'resultados.jsonl')
L, TETO = 3201, T6.TETO
SEMENTES = range(400, 800)
PONTOS = {1.07: (0.355, 0.3575, 0.36), 1.29: (0.35, 0.3525, 0.355), 1.367: (0.2, 0.205, 0.21), 1.45: (0.2, 0.205, 0.21),
          1.55: (0.1325, 0.134, 0.135), 1.633: (0.145, 0.146, 0.1475)}


def custo(b, p):
    """Segundos por realização, em média, pelos pilotos do Teste 6. Só serve para prever o fim da rodada."""
    return {1.07: 3, 1.29: 9, 1.367: 13, 1.45: 20, 1.55: 13}.get(b) or (185 if p < 0.1455 else 160 if p < 0.147 else 140)


def tarefas():
    """[('T7', b, L, p, s, sem desfecho anterior)], as mais caras primeiro."""
    T = [('T7', b, L, p, s, (2, 0.0, 0, 0)) for b, ps in PONTOS.items() for p in ps for s in SEMENTES]
    T.sort(key=lambda x: (-custo(x[1], x[3]), x[3], x[4]))
    return T


def ler():
    """{(b, L, p, s): linha}. Uma linha cortada por uma interrupção é ignorada e refeita."""
    d = {}
    if os.path.exists(SAIDA):
        for linha in open(SAIDA, encoding='utf-8'):
            try:
                r = json.loads(linha)
                d[(r['b'], r['L'], r['p'], r['s'])] = r
            except (ValueError, KeyError):
                pass
    return d


def teste(n_proc):
    """Refaz 44 realizações gravadas de L = 201 e 401 e cronometra duas de L = 3201 com sementes fora das do teste."""
    import glob
    DL.compila()
    alvo = []
    for arquivo in sorted(glob.glob(os.path.join(DL.GRAVADAS, 'resultados_b*.json'))):
        d = json.load(open(arquivo, encoding='utf-8'))
        b = float(os.path.basename(arquivo)[len('resultados_b'):-len('.json')])
        for lado in (201, 401):
            v = sorted((v for k, v in d.items() if k.startswith('L') and v['L'] == lado), key=lambda v: abs(sum(v['alc']) - 200))[0]
            alvo += [('T', b, lado, v['p'], s, (v['alc'][s], v['frac'][s], v['t'][s], 3000)) for s in (0, 1)]
    with ProcessPoolExecutor(n_proc) as ex:
        R = list(ex.map(T6._faz, alvo))
    ruins = [r for r in R if 'erro' in r or T6.difere(r)]
    print(f'{len(R) - len(ruins)} de {len(R)} iguais às gravadas')
    for b, p in ((1.55, 0.1375), (1.29, 0.345)):
        r = T6._faz(('T', b, L, p, 1000, (2, 0, 0, 0)))
        print(f'  L = 3201, b = {b}, p = {p}, semente 1000 (fora das do teste): {r["seg"]} s')
    print('INSTALAÇÃO CONFERE' if not ruins and len(R) == 44 else f'HÁ DIFERENÇAS: não rode; mande esta saída\n{ruins}')


def main():
    a = argparse.ArgumentParser(description='Teste 7 (ver o começo do arquivo e PREREGISTRO_teste7.md).')
    a.add_argument('--teste', action='store_true')
    a.add_argument('--resumo', action='store_true')
    a.add_argument('--processos', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = a.parse_args()
    if a.teste:
        return teste(a.processos)
    T, feitas = tarefas(), ler()
    faltam = [x for x in T if x[1:5] not in feitas]
    print(f'{len(T)} realizações no teste; faltam {len(faltam)}; {a.processos} processos', flush=True)
    if a.resumo or not faltam:
        return
    DL.compila()
    os.makedirs(PASTA, exist_ok=True)
    cortada = os.path.exists(SAIDA) and os.path.getsize(SAIDA) and open(SAIDA, 'rb').read()[-1:] != b'\n'
    ini = ultimo = time.time()
    fila, rodando, falhas, feitos = collections.deque(faltam), {}, [], 0
    quebras, juntas = 0, a.processos
    total, pronto = sum(custo(x[1], x[3]) for x in faltam), 0.0
    ex = ProcessPoolExecutor(a.processos, initializer=T6._iniciar)
    try:
        with open(SAIDA, 'a', encoding='utf-8', newline='\n') as f:
            if cortada:                       # a última linha ficou pela metade numa interrupção: a próxima começa em outra
                f.write('\n')
            while fila or rodando:
                quebrou = ''
                while fila and len(rodando) < juntas and not quebrou:
                    x = fila.popleft()
                    try:
                        rodando[ex.submit(T6._faz, x)] = x
                    except BrokenProcessPool:
                        fila.appendleft(x)
                        quebrou = 'um processo morreu'
                for q in wait(rodando, timeout=5, return_when=FIRST_COMPLETED).done:
                    x = rodando.pop(q)
                    try:
                        r = q.result()
                    except BrokenProcessPool:
                        fila.appendleft(x)
                        quebrou = 'um processo morreu'
                        continue
                    if r.get('memoria'):
                        fila.appendleft(x)
                        quebrou = 'faltou memória'
                    elif 'erro' in r:
                        falhas.append(x)
                        print(f'  FALHOU: {x[:5]}: {r["erro"]}', flush=True)
                    else:
                        del r['antes']
                        f.write(json.dumps(r) + '\n')
                        feitos += 1
                        pronto += custo(x[1], x[3])
                f.flush()
                if quebrou:                   # abre outros processos, um a menos, o que também devolve a memória presa
                    quebras += 1
                    if quebras > a.processos + 10:
                        sys.exit(f'{quebrou}, mesmo com {juntas} processo(s): mande esta saída. O que terminou está gravado.')
                    fila.extendleft(rodando.values())
                    rodando.clear()
                    T6._encerra(ex)
                    juntas = max(1, juntas - 1)
                    print(f'  {quebrou}: recomeça as que estavam em andamento, com {juntas} processo(s)', flush=True)
                    ex = ProcessPoolExecutor(juntas, initializer=T6._iniciar)
                if time.time() - ultimo > 120 or not (fila or rodando):
                    ultimo = time.time()
                    h = (ultimo - ini) / 3600
                    falta = f'; faltam cerca de {h * (total / pronto - 1):.1f} h' if pronto > 0.03 * total and (fila or rodando) else ''
                    print(f'  {h:6.2f} h: {feitos} de {len(faltam)}{falta}', flush=True)
    except KeyboardInterrupt:
        print('\n[interrompido] O que terminou está gravado; o mesmo comando continua de onde parou.', flush=True)
        sys.exit(1)
    finally:                                  # em qualquer saída, nenhum processo fica trabalhando sem gravar
        T6._encerra(ex)
    if falhas:
        print(f'{len(falhas)} realizações falharam: mande esta saída. O mesmo comando tenta de novo só as que faltam.')
        sys.exit(1)
    print('Completo. Agora: python analise_teste7.py')


if __name__ == '__main__':
    main()
