"""
analise_teste6.py — aplica ao Teste 6 as regras de PREREGISTRO_teste6.md. Não simula nada.

    python analise_teste6.py            (em Latex/scripts_figuras/, depois de teste6.py)

Lê as realizações gravadas de sempre (pelos mesmos carregadores de tabelas_limiar.py), as do Teste 6 e os números publicados,
em resultados_verificacao/tabelas_limiar.json. Só mostra desfechos com a Parte A completa. Grava em resultados_verificacao/:
analise_teste6.txt.
"""
import collections
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import tab_5_03_pareado_limiares as TP  # noqa: E402
import tabelas_limiar as TL  # noqa: E402
import teste6 as T6  # noqa: E402

VERIF = os.path.join(AQUI, 'resultados_verificacao')
RAIOS = (100, 200, 400, 800, 1599)
LINHAS = []


def out(s=''):
    print(s)
    LINHAS.append(s)


def v(x, casas=4):
    return 'n/d' if x is None or not np.isfinite(x) else f'{x:.{casas}f}'.replace('.', ',')


def p0_de(alc_por_p, conta):
    """O menor p da grade a partir do qual nenhuma realização está nos desfechos de conta, nele e em todos os p acima."""
    res = None
    for p in sorted(alc_por_p, reverse=True):
        if np.isin(alc_por_p[p], conta).any():
            break
        res = p
    return res


def main():
    T, R = T6.tarefas(), T6.ler()
    falta = collections.Counter(x[0] for x in T if x[1:5] not in R)
    if falta['A']:
        sys.exit(f"Faltam {falta['A']} realizações da Parte A e {falta['B']} da B: nenhum desfecho é mostrado antes de a Parte A "
                 'estar completa (python teste6.py continua de onde parou).')
    dd = TL.carregar_dados()
    D, AT5 = dd['D'], dd['AT5']
    pub = {float(b): r for b, r in json.load(open(os.path.join(VERIF, 'tabelas_limiar.json'), encoding='utf-8'))['b'].items()}
    bs = [b for b in TL.B_SEIS]

    # os desfechos sem teto: os do motor, com as indecisas trocadas pelo que o Teste 6 deu
    novo = {}
    for b in bs:
        for L in D[b]:
            novo[(b, L)] = {}
            for p, e in D[b][L].items():
                a = e['alc'].copy()
                for s in np.where(a == 2)[0]:
                    a[s] = R[(b, L, p, int(s))]['alc']
                novo[(b, L)][p] = a

    out('TESTE 6 — o destino das indecisas (regras em PREREGISTRO_teste6.md)')
    out('\n1. CONFERÊNCIA (regra 1): as realizações de L = 3201 que o motor decidiu, refeitas por outro algoritmo')
    B = [r for r in R.values() if r['parte'] == 'B']
    ruins = [r for r in B if T6.difere(r)]
    out(f"   feitas: {len(B)} de {sum(x[0] == 'B' for x in T)}; que alcançam: {sum(r['antes'][0] == 1 for r in B)}; diferentes "
        f'(desfecho, ou território e instante num alcance): {len(ruins)}')
    for r in ruins[:20]:
        out(f'   DIFERENTE: {r}')
    if ruins:
        out('   REGRA 1: há diferenças. Nada do Teste 6 entra no texto antes de elas serem explicadas.')

    out('\n2. O DESTINO DAS INDECISAS (Parte A), com teto de 100 000 passos')
    out('      L       b   indecisas   ancoram   alcançam   seguem   último alcance, passo   seguem com sítio novo após 50 000')
    A = [r for r in R.values() if r['parte'] == 'A']
    tot = np.zeros(4, int)

    def linha(rotulo, c):
        n = collections.Counter(r['alc'] for r in c)
        ult = max((r['t'] for r in c if r['alc'] == 1), default=0)
        out(f"{rotulo}{len(c):12d}{n[0]:10d}{n[1]:11d}{n[2]:9d}{ult if ult else '---':>24}"
            f"{sum(r['alc'] == 2 and r['t_novo'] > 50000 for r in c):37d}")
        return np.array([len(c), n[0], n[1], n[2]])
    for L in sorted({r['L'] for r in A}):
        for b in bs:
            c = [r for r in A if (r['L'], r['b']) == (L, b)]
            if c:
                tot += linha(f'{L:7d}{v(b, 3):>8}', c)
    out('  todas        ' + f'{tot[0]:12d}{tot[1]:10d}{tot[2]:11d}{tot[3]:9d}')
    out('   por p, em L = 3201:')
    for b in bs:
        for p in sorted(D[b][3201]):
            c = [r for r in A if (r['L'], r['b'], r['p']) == (3201, b, p)]
            if c:
                linha(f'{v(b, 3):>7}{v(p):>8}', c)

    out('\n3. A COTA PARA QUALQUER TETO (regra 2): o menor p a partir do qual nenhuma realização alcança nem segue indecisa')
    out('       b   cota com teto   sem teto: antes   agora (L)   em p0, em L = 3201: seguem   alcançaram   por tamanho, agora')
    sem = {}
    for b in bs:
        por_L = {L: p0_de(novo[(b, L)], (1, 2)) for L in sorted(D[b]) if D[b][L]}
        validos = [(q, -L) for L, q in por_L.items() if q is not None]
        sem[b] = min(validos) if validos else (np.nan, 0)
        p0 = pub[b]['cota']
        a = novo[(b, 3201)][p0]
        depois = sum(int((novo[(b, 3201)][p] == 1).sum()) for p in novo[(b, 3201)] if p >= p0)
        out(f"{v(b, 3):>8}{v(p0):>16}{v(pub[b]['cota_sem_teto']):>18}{v(sem[b][0]) + f' ({-sem[b][1]})':>17}"
            f"{int((a == 2).sum()):27d}{depois:13d}   " + ', '.join(f'{L}: {v(q)}' for L, q in por_L.items()))
    out('   Onde sobram k indecisas em p0, o texto dá também o limite com elas contadas como alcance, k/400.')

    out('\n4. OS DEGRAUS (regra 3): folga entre os intervalos sem ajuste, com a cota para qualquer teto (positiva: separados)')
    for nome, b1, b2 in TL.DEGRAUS:
        if b1 in sem and b2 in sem:
            c1, c2 = pub[b1]['cruzamento_final'], pub[b2]['cruzamento_final']
            antes = max(c1, c2) - min(pub[b1]['cota_sem_teto'], pub[b2]['cota_sem_teto'])
            com = max(c1, c2) - min(pub[b1]['cota'], pub[b2]['cota'])
            agora = max(c1, c2) - min(sem[b1][0], sem[b2][0])
            out(f'   {nome}: com o teto {v(com)}; sem teto, antes {v(antes)}, agora {v(agora)} -> '
                f"{'SEPARADOS' if agora > 0 else 'sobrepostos'}")

    out('\n5. O DESLOCAMENTO EM 7/5 (regra 4): L = 801, p = 0,22, b = 1,367 -> 1,45, McNemar exato bilateral')
    for rotulo, a1, a2 in (('antes', D[1.367][801][0.22]['alc'], D[1.45][801][0.22]['alc']),
                           ('agora', novo[(1.367, 801)][0.22], novo[(1.45, 801)][0.22])):
        c = TP.contagens(a1, a2)
        g, l = c[(0, 1)] + c[(2, 1)], c[(1, 0)] + c[(1, 2)]
        gw, lw = TP.pior_caso(c, g, l)
        pv, pw = TP.mcnemar(g, l), TP.mcnemar(gw, lw)
        out(f'   {rotulo}: indecisas {int((a1 == 2).sum())} e {int((a2 == 2).sum())}; ganham {g}, perdem {l}, valor-p '
            f'{TP.fmt_p(pv)}; no pior caso, {gw} e {lw}, {TP.fmt_p(pw)}')
    ok = g > l and pv < 0.05 and gw > lw and pw < 0.05
    out(f"   REGRA 4: deslocamento em 7/5 {'CONFIRMADO' if ok else 'NÃO CONFIRMADO'}")
    out('   sem inferência, P_alc em p = 0,21, b = 1,367 e 1,45 (seguem indecisas): ' + '; '.join(
        f'L = {L}: ' + ' e '.join(f"{v(float((novo[(b, L)][0.21] == 1).mean()))} ({int((novo[(b, L)][0.21] == 2).sum())})"
                                  for b in (1.367, 1.45)) for L in (801, 1601, 3201)))

    out('\n6. A MEIA ALTURA (regra 5): publicada, com o teto do tamanho, e com os desfechos sem teto')
    out('       b      L   publicada   sem teto   mudança   metade da banda de 68%   com as que seguem como alcance')
    for b in bs:
        for L in (801, 1601, 3201):
            gr = AT5.ATD.grade(D[b], L)
            f = [AT5.F.meia_altura(gr, [np.isin(novo[(b, L)][p], c).mean() for p in gr]) for c in ((1,), (1, 2))]
            y, bd = pub[b]['meia_altura'][str(L)], pub[b]['meia_altura_banda'][str(L)]
            meia = (bd[1] - bd[0]) / 2
            out(f"{v(b, 3):>8}{L:7d}{v(y):>12}{v(f[0]):>11}{v(f[0] - y, 5):>10}{v(meia, 5):>25}{v(f[1]):>34}"
                + ('   PASSA DA METADE DA BANDA' if abs(f[0] - y) > meia else ''))

    out('\n7. O ALCANCE MÁXIMO EM L = 3201 (exploratório): fração das 400 cuja frente chegou à distância r')
    R3 = collections.defaultdict(list)
    for r in R.values():
        if r['L'] == 3201:
            R3[(r['b'], r['p'])].append(r)
    if falta['B']:
        out(f"   (faltam {falta['B']} da Parte B: só os p completos)")
    out('       b       p' + ''.join(f'{f"r = {x}":>10}' for x in RAIOS) + '   das que passam de 400, chegam a 800   de 800 a 1599')
    for (b, p), c in sorted(R3.items()):
        if len(c) == 400:
            n = [sum(r['ext'] >= x for r in c) for x in RAIOS]
            out(f'{v(b, 3):>8}{v(p):>8}' + ''.join(f'{v(x / 400):>10}' for x in n)
                + f"{v(n[3] / n[2]) if n[2] else '---':>39}{v(n[4] / n[3]) if n[3] else '---':>17}")
    with open(os.path.join(VERIF, 'analise_teste6.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(LINHAS) + '\n')
    print('\n  [gravado] resultados_verificacao/analise_teste6.txt')


if __name__ == '__main__':
    main()
