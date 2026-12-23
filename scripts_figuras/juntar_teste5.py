"""
Junta a Parte D do Teste 5 rodada em duas máquinas (teste5.py na principal, teste5_maquina2.py na outra).

    python juntar_teste5.py --estado C:\\caminho\\da\\maquina2\\resultados.jsonl
        só conta sementes: até onde a principal está completa (subindo de 0) e até onde a segunda
        está completa (descendo de 399). Pode rodar com as duas simulações ligadas.
    python juntar_teste5.py --conferir C:\\caminho\\da\\maquina2\\resultados.jsonl
        não muda nada: conta o que falta na UNIÃO das duas máquinas, ponto a ponto, e compara campo a campo
        as realizações que as duas fizeram. Pode rodar com as simulações ligadas.
    python juntar_teste5.py --juntar C:\\caminho\\da\\maquina2\\resultados.jsonl
        com a principal PARADA: guarda uma cópia do arquivo principal, confere que as realizações feitas
        nas duas máquinas são idênticas e acrescenta ao arquivo principal as que só a segunda fez.

Não lê nem imprime desfechos (alcance, território, tempo): só conta realizações e compara os registros
campo a campo. Depois de juntar, rode python teste5.py --partes D na principal para completar o que
faltar (em geral, as poucas realizações que estavam em curso quando as rodadas foram paradas).
"""
import json
import os
import shutil
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
ARQ_PRINCIPAL = os.path.join(AQUI, 'teste5_moore1_eps1e-05_n09', 'resultados.jsonl')
ARQ_GRADE_D = os.path.join(AQUI, 'resultados_verificacao', 'grade_3201_teste5.json')
N = 400
CAMPOS = ('alc', 'frac', 't', 'teto', 'marcos')


def chave(r):
    return (r['parte'], r['b'], r['L'], round(r['p'], 4), r['s'])


REPETIDAS = {}


def ler_d(arq):
    """Registros da Parte D, por chave; com linhas repetidas, fica a primeira e conta-se se diferem.
    Uma última linha cortada (arquivo copiado durante a escrita) é ignorada com aviso."""
    d, rep, dif = {}, 0, 0
    linhas = open(arq, encoding='utf-8').read().split('\n')
    for i, linha in enumerate(linhas):
        if not linha.strip():
            continue
        try:
            r = json.loads(linha)
        except json.JSONDecodeError:
            print(f'  [aviso] linha {i + 1} de {os.path.basename(os.path.dirname(arq)) or arq} incompleta: ignorada')
            continue
        if r.get('parte') != 'D':
            continue
        k = chave(r)
        if k in d:
            rep += 1
            dif += any(d[k].get(c) != r.get(c) for c in CAMPOS)
        else:
            d[k] = r
    REPETIDAS[arq] = (rep, dif)
    return d


def pontos():
    g = json.load(open(ARQ_GRADE_D, encoding='utf-8'))
    return [(float(b), 3201, round(p, 4)) for b, ps in g['grade'].items() for p in ps]


def completas(d, pts):
    """Sementes presentes em todos os pontos."""
    return {s for s in range(N) if all(('D', b, L, p, s) in d for b, L, p in pts)}


def estado(arq2):
    pts = pontos()
    d1, d2 = ler_d(ARQ_PRINCIPAL), ler_d(arq2)
    c1, c2 = completas(d1, pts), completas(d2, pts)
    sobe = next((s for s in range(N) if s not in c1), N)       # principal completa de 0 a sobe - 1
    desce = next((s for s in range(N - 1, -1, -1) if s not in c2), -1)  # segunda completa de desce + 1 a 399
    print(f'{len(pts)} pontos na grade de L = 3201')
    print(f'  principal: {len(d1)} realizações; sementes completas de 0 a {sobe - 1} ({sobe})')
    print(f'  segunda:   {len(d2)} realizações; sementes completas de {desce + 1} a {N - 1} ({N - 1 - desce})')
    faltam = len([s for s in range(N) if s not in c1 and s not in c2])
    print(f'  sementes ainda sem nenhuma das duas máquinas completas: {faltam}')
    falta_uniao = [(b, L, p, s) for b, L, p in pts for s in range(N)
                   if ('D', b, L, p, s) not in d1 and ('D', b, L, p, s) not in d2]
    print(f'  realizações que faltam na união das duas: {len(falta_uniao)} de {len(pts) * N}')
    if not falta_uniao or sobe > desce:
        print('  AS DUAS SE ENCONTRARAM: pare as duas (Ctrl+C) e rode --juntar')


def conferir(arq2):
    pts = pontos()
    d1, d2 = ler_d(ARQ_PRINCIPAL), ler_d(arq2)
    for nome, arq in (('principal', ARQ_PRINCIPAL), ('segunda', arq2)):
        rep, dif = REPETIDAS[arq]
        print(f'  {nome}: {rep} linhas repetidas dentro do arquivo, {dif} delas com conteúdo diferente')
    fora = [k for d in (d1, d2) for k in d if (k[1], k[2], k[3]) not in set(pts) or not 0 <= k[4] < N]
    print(f'  realizações fora da grade ou das sementes 0 a 399: {len(fora)}')
    comuns = sorted(set(d1) & set(d2))
    difer = [k for k in comuns if any(d1[k].get(c) != d2[k].get(c) for c in CAMPOS)]
    print(f'  feitas nas duas máquinas: {len(comuns)}; idênticas campo a campo: {len(comuns) - len(difer)}; '
          f'diferentes: {len(difer)}' + (' <- mande-me esta saída' if difer else ''))
    if comuns:
        ss = sorted({k[4] for k in comuns})
        print(f'    (sementes das realizações em comum: {ss[0]} a {ss[-1]})')
    falta = {}
    for b, L, p in pts:
        n = sum(1 for s in range(N) if ('D', b, L, p, s) not in d1 and ('D', b, L, p, s) not in d2)
        if n:
            falta[(b, p)] = [s for s in range(N) if ('D', b, L, p, s) not in d1 and ('D', b, L, p, s) not in d2]
    tot = sum(len(v) for v in falta.values())
    print(f'  faltam na união: {tot} de {len(pts) * N}')
    for (b, p), ss in sorted(falta.items()):
        print(f'    b = {b}, p = {p}: sementes {ss}')


def juntar(arq2):
    pts = pontos()
    d1, d2 = ler_d(ARQ_PRINCIPAL), ler_d(arq2)
    comuns = sorted(set(d1) & set(d2))
    difer = [k for k in comuns if any(d1[k].get(c) != d2[k].get(c) for c in CAMPOS)]
    print(f'realizações nas duas máquinas: {len(comuns)}; idênticas: {len(comuns) - len(difer)}; '
          f'diferentes: {len(difer)}')
    if difer:
        print('[PARE] há realizações diferentes entre as máquinas; nada foi juntado. Mande-me esta saída. '
              'Primeiras chaves: ' + '; '.join(str(k) for k in difer[:5]))
        sys.exit(1)
    novas = [k for k in d2 if k not in d1]
    copia = ARQ_PRINCIPAL + time.strftime('.antes_de_juntar_%Y%m%d_%H%M%S')
    shutil.copy2(ARQ_PRINCIPAL, copia)
    with open(ARQ_PRINCIPAL, 'a', encoding='utf-8') as f:
        for k in sorted(novas, key=lambda k: (k[4], k[1], k[3])):
            f.write(json.dumps(d2[k]) + '\n')
    d = ler_d(ARQ_PRINCIPAL)
    faltam = sum(1 for b, L, p in pts for s in range(N) if ('D', b, L, p, s) not in d)
    print(f'cópia do arquivo principal: {copia}')
    print(f'acrescentadas ao principal: {len(novas)}; Parte D agora com {len(d)} de {len(pts) * N} '
          f'realizações; faltam {faltam}')
    print('próximo passo: python teste5.py --partes D (completa o que faltar; se faltar 0, termina na hora)')


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) == 2 and a[0] in ('--estado', '--conferir', '--juntar'):
        {'--estado': estado, '--conferir': conferir, '--juntar': juntar}[a[0]](a[1])
    else:
        sys.exit(__doc__)
