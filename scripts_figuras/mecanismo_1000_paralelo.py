"""
Catálogo das razões críticas (Seção 5.2) com 1000 sementes por ponto (b, p), em paralelo.

    python mecanismo_1000_paralelo.py --conferir   # ~1 min: refaz sementes já gravadas e confere
    python mecanismo_1000_paralelo.py              # completa até 1000 sementes (retomável)

Usa exatamente a realização de mecanismo_fronteira.py (função uma_rodada, mesmo motor, mesmos
CASOS, mesma SEMENTE_BASE e mesmo T_MAX) e grava nos MESMOS arquivos
mecanismo_v1_moore1_eps1e-05_n09/mecanismo_b*.json, acrescentando às listas de cada ponto as
sementes que faltam, na ordem das sementes. As sementes já gravadas não são tocadas.

Antes: 100 sementes por ponto (200 por b). Depois: 1000 por ponto (2000 por b).

Cada realização terminada vai para mecanismo_1000_retomada.jsonl (uma linha por realização);
quando um ponto fica completo, ele é passado ao JSON, em ordem. Pode interromper a qualquer
momento: rodando de novo, nada é refeito. No fim, refaz a tabela e o resumo do catálogo
(mecanismo_fronteira.resumo), que a Fig. 5.4 lê.
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import mecanismo_fronteira as MF   # noqa: E402

ALVO = 1000
L = 101
RETOMADA = os.path.join(MF.PASTA, 'mecanismo_1000_retomada.jsonl')
_DIR = None


def realizacao(args):
    global _DIR
    b, p, s = args
    if _DIR is None:
        _DIR = MF.motor.gerar_vizinhanca('moore', 1)
    MF.configurar_motor(b)
    d, t, pares, dec = MF.uma_rodada(L, p, b, MF.SEMENTE_BASE + s, _DIR)
    return dict(b=b, p=p, s=s, desfecho=d, t=t, pares=pares, decisivas=dec)


def _limpo(x):
    """converte tipos do NumPy em tipos do Python, para o JSON"""
    return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))


def ler_retomada():
    feitas = {}
    if os.path.exists(RETOMADA):
        with open(RETOMADA, encoding='utf-8') as f:
            for linha in f:
                linha = linha.strip()
                if linha:
                    r = json.loads(linha)
                    feitas[(r['b'], round(r['p'], 4), r['s'])] = r
    return feitas


def consolidar(b, ps, dados, feitas):
    mudou = False
    for p in ps:
        k = f"L{L}_p{p:.4f}"
        ent = dados.get(k) or dict(L=L, p=p, b=b, desfecho=[], t=[], pares=[], decisivas=[])
        s = len(ent['desfecho'])
        while s < ALVO and (b, round(p, 4), s) in feitas:
            r = feitas[(b, round(p, 4), s)]
            for c in ('desfecho', 't', 'pares', 'decisivas'):
                ent[c].append(r[c])
            s += 1
            mudou = True
        dados[k] = ent
    return mudou


def conferir():
    alvo = []
    for b, ps in MF.CASOS[::2]:
        dados = MF.carregar(b)
        ent = dados[f"L{L}_p{ps[0]:.4f}"]
        for s in range(4):
            alvo.append(((b, ps[0], s), dict(desfecho=ent['desfecho'][s], t=ent['t'][s],
                                             pares=ent['pares'][s], decisivas=ent['decisivas'][s])))
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1), mp_context=ctx) as ex:
        res = list(ex.map(realizacao, [a for a, _ in alvo]))
    ok = True
    for (args, g), r in zip(alvo, res):
        r = _limpo(r)
        igual = all(_limpo(g[c]) == r[c] for c in ('desfecho', 't', 'pares', 'decisivas'))
        ok &= igual
        if not igual:
            print(f'  DIFERENTE: b={args[0]} p={args[1]} semente {args[2]}')
    print('  conferência: ' + ('tudo igual' if ok else 'HÁ DIFERENÇAS (não rode o resto; me avise)'))


def main():
    feitas = ler_retomada()
    tarefas = []
    for b, ps in MF.CASOS:
        dados = MF.carregar(b)
        if consolidar(b, ps, dados, feitas):
            MF.gravar(b, dados)
        for p in ps:
            n = len(dados.get(f"L{L}_p{p:.4f}", {}).get('desfecho', []))
            tarefas += [(b, p, s) for s in range(n, ALVO) if (b, round(p, 4), s) not in feitas]
    total = len(tarefas)
    print(f'{total} realizações a fazer', flush=True)
    if total:
        ctx = multiprocessing.get_context('spawn')
        t0 = time.time()
        with open(RETOMADA, 'a', encoding='utf-8') as f, \
                ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1), mp_context=ctx) as ex:
            futs = [ex.submit(realizacao, a) for a in tarefas]
            for i, fu in enumerate(as_completed(futs), 1):
                f.write(json.dumps(_limpo(fu.result())) + '\n')
                if i % 200 == 0 or i == total:
                    f.flush()
                    dt = time.time() - t0
                    print(f'  {i}/{total}  {dt / 60:.1f} min; faltam ~{dt / i * (total - i) / 60:.0f} min', flush=True)
    feitas = ler_retomada()
    for b, ps in MF.CASOS:
        dados = MF.carregar(b)
        consolidar(b, ps, dados, feitas)
        MF.gravar(b, dados)
        n = {p: len(dados[f"L{L}_p{p:.4f}"]['desfecho']) for p in ps}
        print(f'  b = {b}: sementes por p {n}' + ('' if min(n.values()) >= ALVO else '  (INCOMPLETO)'))
    MF.resumo()
    print('pronto.')


if __name__ == '__main__':
    if '--conferir' in sys.argv:
        conferir()
    else:
        main()
