"""
indecisos_degraus.py — o que fazem as colônias indecisas do Teste 4. Não simula; leva segundos.

Por quê: nos dois valores de b em que o colchete se inverteu (1,55 e 1,633), a casa da meia altura
de L = 1601 concentra as realizações que chegam ao teto de passos sem alcançar a borda nem repetir
um estado (indecisas), e elas são contadas como não alcance. Se essas colônias ainda crescem, o teto
pode estar baixando a meia altura, e a inversão pode vir dele; se estão paradas, com atividade só
interna, a convenção adotada é a que os dados sustentam, como em L <= 401 (Tabela 5.4).

Lê testes_degraus_moore1_eps1e-05_n09/resultados.jsonl, gravado por testes_degraus.py, em que cada
realização traz o desfecho e o território nos marcos de 3000, 6000 e 12 000 passos (os menores que o
teto) e no fim (teto de 20 000 em L = 401 e 801; de 12 000 em L = 1601). Para cada (b, L, p) com
realizações decididas depois do primeiro marco ou indecisas no fim, mostra:
  1. quantas seguem indecisas em cada marco e quantas se decidem entre dois marcos, por alcance (A)
     ou por ancoramento (T, de travou);
  2. para as indecisas no fim, se ainda crescem: a razão r entre o território no fim e no marco
     anterior (12 000 -> 20 000 em L <= 801; 6000 -> 12 000 em L = 1601); "parada": r < 1,01;
     "lenta": 1,01 <= r < 1,10; "crescendo": r >= 1,10;
  3. o tempo de processador gasto com elas, que estima o custo de refazê-las com um teto maior
     (refazer do zero com um teto k vezes maior custa cerca de k vezes esse tempo).

Uso, na pasta scripts_figuras (a mesma de testes_degraus.py):
    python indecisos_degraus.py
Saída: na tela e em resultados_verificacao/indecisos_degraus.txt. Não altera nenhum arquivo existente.
"""
import collections
import json
import os
import statistics
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
ARQ = os.path.join(AQUI, 'testes_degraus_moore1_eps1e-05_n09', 'resultados.jsonl')
SAIDA = os.path.join(AQUI, 'resultados_verificacao', 'indecisos_degraus.txt')
NOME = {0: 'T', 1: 'A', 2: 'I'}


def ler(arq):
    regs = {}
    with open(arq, encoding='utf-8') as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue
            r = json.loads(linha)
            regs[(r['b'], r['L'], round(r['p'], 4), r['s'])] = r   # a última gravação vale
    return list(regs.values())


def estados(r):
    """[(instante, código, território)] nos marcos e no fim, em ordem."""
    seq = [(int(m), v[0], v[1]) for m, v in r['marcos'].items()]
    seq.sort()
    seq.append((r['teto'], r['alc'], r['frac']))
    return seq


def quartis(xs):
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0], xs[0], xs[0]
    q = statistics.quantiles(xs, n=4, method='inclusive')
    return q[0], q[1], q[2]


def main():
    if not os.path.exists(ARQ):
        sys.exit(f'não achei {ARQ}: rode na pasta scripts_figuras')
    regs = ler(ARQ)
    celulas = collections.defaultdict(list)
    for r in regs:
        celulas[(r['b'], r['L'], round(r['p'], 4))].append(r)

    out = []
    pr = out.append
    pr('O QUE FAZEM AS COLÔNIAS INDECISAS DO TESTE 4 (sem simular)')
    pr(f'arquivo: {ARQ}; {len(regs)} realizações')
    pr('marcos: instante, número de indecisas; entre dois marcos: A = alcançaram, T = ancoraram (travaram)')
    pr('r = território no fim / território no marco anterior, para as indecisas no fim')
    pr('parada: r < 1,01; lenta: 1,01 <= r < 1,10; crescendo: r >= 1,10')
    pr('')
    tot = collections.Counter()
    for chave in sorted(celulas):
        b, L, p = chave
        rs = celulas[chave]
        seqs = [estados(r) for r in rs]
        insts = [t for t, _, _ in seqs[0]]
        n_ind = [sum(1 for s in seqs if s[k][1] == 2) for k in range(len(insts))]
        tardias = sum(1 for s in seqs if s[0][1] == 2 and s[-1][1] != 2)
        if n_ind[-1] == 0 and tardias == 0:
            continue
        pr(f'b = {b}, L = {L}, p = {p:.2f}: {len(rs)} realizações')
        pr('   indecisas nos marcos: ' + ', '.join(f't = {t}: {n}' for t, n in zip(insts, n_ind)))
        trechos = []
        for k in range(1, len(insts)):
            a = sum(1 for s in seqs if s[k - 1][1] == 2 and s[k][1] == 1)
            tr = sum(1 for s in seqs if s[k - 1][1] == 2 and s[k][1] == 0)
            trechos.append(f'{insts[k - 1]} a {insts[k]}: {a} A, {tr} T')
        pr('   decididas entre marcos: ' + '; '.join(trechos))
        ind = [s for s, r in zip(seqs, rs) if s[-1][1] == 2]
        if ind:
            razoes = [s[-1][2] / s[-2][2] if s[-2][2] > 0 else float('inf') for s in ind]
            parada = sum(1 for x in razoes if x < 1.01)
            lenta = sum(1 for x in razoes if 1.01 <= x < 1.10)
            cresce = sum(1 for x in razoes if x >= 1.10)
            q1, q2, q3 = quartis([x for x in razoes if x != float('inf')] or [float('nan')])
            terr = [s[-1][2] for s in ind]
            seg = [r['seg'] for s, r in zip(seqs, rs) if s[-1][1] == 2]
            pr(f'   indecisas no fim ({len(ind)}), de t = {ind[0][-2][0]} a {ind[0][-1][0]}: parada {parada}, '
               f'lenta {lenta}, crescendo {cresce}; r: mediana {q2:.3f} (quartis {q1:.3f} e {q3:.3f}), '
               f'máximo {max(razoes):.3f}')
            pr(f'   território das indecisas no fim: mediana {statistics.median(terr):.4f}, '
               f'máximo {max(terr):.4f}; tempo gasto com elas: {sum(seg) / 3600:.1f} h de processador '
               f'(média {statistics.mean(seg):.0f} s)')
            tot['indecisas'] += len(ind)
            tot['parada'] += parada
            tot['lenta'] += lenta
            tot['crescendo'] += cresce
            tot['seg'] += sum(seg)
        pr('')
    pr('TOTAL das indecisas no fim: {indecisas}; parada {parada}, lenta {lenta}, crescendo {crescendo}; '
       '{h:.1f} h de processador gastas com elas'.format(h=tot['seg'] / 3600, **tot))
    texto = '\n'.join(out)
    print(texto)
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    with open(SAIDA, 'w', encoding='utf-8') as f:
        f.write(texto + '\n')
    print(f'\n(gravado em {SAIDA})')


if __name__ == '__main__':
    main()
