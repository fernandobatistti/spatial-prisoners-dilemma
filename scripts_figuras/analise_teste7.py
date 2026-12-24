"""
analise_teste7.py — aplica ao Teste 7 as regras de PREREGISTRO_teste7.md. Não simula nada.

    python analise_teste7.py            (em Latex/scripts_figuras/, depois de teste7.py)

Só mostra desfechos com as 7200 realizações feitas. Grava em resultados_verificacao/: analise_teste7.txt. Com os dados do Teste 6 na
pasta, dá ao lado, só para comparar, os mesmos números das sementes antigas, de onde a pergunta nasceu.
Escrito com o Claude Opus 5.6.
"""
import json
import os
import sys

from scipy.stats import beta

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import teste7 as T7  # noqa: E402

CORTE = 0.95                      # o da razão do teste sem ajuste
R1, R2 = 800, T7.L // 2 - 1       # 1599: a borda
CRUZAMENTO = {1.07: 0.3579, 1.29: 0.3508, 1.367: 0.2053, 1.45: 0.2066, 1.55: 0.1323, 1.633: 0.1459}
PONTO = {1.07: (0.3590, 0.0015), 1.29: (0.3516, 0.0016), 1.367: (0.2054, 0.0007), 1.45: (0.2080, 0.0019), 1.55: (0.1330, 0.0011),
         1.633: (0.1461, 0.0006)}
LINHAS = []


def out(s=''):
    print(s)
    LINHAS.append(s)


def v(x, casas=4):
    return f'{x:.{casas}f}'.replace('.', ',')


def clopper_pearson(k, n):
    """Intervalo exato de 95%, bilateral, da probabilidade com k sucessos em n."""
    return (0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))), (1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)))


def classe(k, n):
    """S: satura (o intervalo da razão fica todo em 0,95 ou acima); D: decai (todo abaixo); ?: não decide."""
    if n == 0:
        return '?'
    lo, hi = clopper_pearson(k, n)
    return 'S' if lo >= CORTE else 'D' if hi < CORTE else '?'


def conta(c):
    """(n400, n800, n1599, indecisas que passaram de 800, indecisas que não passaram)"""
    n = [sum(r['ext'] >= x for r in c) for x in (400, R1, R2)]
    ind = [r for r in c if r['alc'] == 2]
    u = sum(r['ext'] >= R1 for r in ind)
    return n + [u, len(ind) - u]


def main():
    R = T7.ler()
    falta = sum(x[1:5] not in R for x in T7.tarefas())
    if falta:
        sys.exit(f'Faltam {falta} realizações: nenhum desfecho é mostrado antes de o teste estar completo (python teste7.py continua '
                 'de onde parou).')
    antigas = {}
    try:
        import teste6 as T6
        for (b, lado, p, s), r in T6.ler().items():
            if lado == T7.L:
                antigas.setdefault((b, p), []).append(r)
    except Exception:
        pass
    out('TESTE 7 — a frente que passou de r = 800 chega a r = 1599? (regras em PREREGISTRO_teste7.md)')
    out('L = 3201, 400 sementes novas por ponto. razão = n(1599)/n(800); S satura, D decai, ? não decide (regra 1)')
    out('\n1. OS PONTOS')
    out('      b       p   n(400)   n(800)   n(1599)    razão   intervalo de 95%   regra 1   indecisas   no pior caso   sementes 0 a 399: '
        'n(800), n(1599), regra 1')
    cl = {}
    for b, ps in T7.PONTOS.items():
        for p in ps:
            n4, n8, n16, u, w = conta([R[(b, T7.L, p, s)] for s in T7.SEMENTES])
            cl[(b, p)] = classe(n16, n8)
            lo, hi = clopper_pearson(n16, n8) if n8 else (0.0, 1.0)
            pior = classe(n16 + u + w, n8 + w)          # as indecisas chegam todas à borda
            c = antigas.get((b, p), [])
            a = conta(c) if len(c) == 400 else None
            out(f'{v(b, 3):>7}{v(p):>8}{n4:9d}{n8:9d}{n16:10d}{v(n16 / n8) if n8 else "---":>9}{f"{v(lo)} a {v(hi)}":>19}{cl[(b, p)]:>10}'
                f'{u + w:12d}{pior if u + w else "---":>15}' + (f'{a[1]:>22}, {a[2]}, {classe(a[2], a[1])}' if a else f"{'---':>22}"))
    out('\n2. A CASA DO LIMIAR EM CADA b (regra 2): entre o maior p que satura e o menor que decai')
    casas = {}
    for b, ps in T7.PONTOS.items():
        S, D = [p for p in ps if cl[(b, p)] == 'S'], [p for p in ps if cl[(b, p)] == 'D']
        if S and D and max(S) < min(D):
            casas[b] = (max(S), min(D))
            e, bar = PONTO[b]
            texto = f'entre {v(max(S))} e {v(min(D))}; ' + ', '.join(
                f'{nome} {v(x)} {"dentro" if max(S) <= x <= min(D) else "FORA"}' for nome, x in
                (('cruzamento', CRUZAMENTO[b]), ('estimativa de ponto', e)))
        else:
            texto = 'nenhuma casa: ' + ('a ordem não se mantém' if S and D else 'falta um ponto que sature' if D else
                                        'falta um ponto que decaia')
        out(f'  {v(b, 3)}: {texto}')
    out('\n3. A PONTA DE BAIXO EM b = 1,29 (regra 3)')
    out('  ' + {'S': 'p = 0,350 satura: a ponta de baixo do intervalo sem ajuste, o cruzamento em 0,3508, FICA ESTABELECIDA',
                'D': 'p = 0,350 decai: o limiar fica abaixo de 0,350, e o cruzamento NÃO é uma estimativa inferior ali',
                '?': 'p = 0,350 não decide: a ponta de baixo CONTINUA não estabelecida'}[cl[(1.29, 0.35)]])
    out('\n4. AS PREVISÕES (seção 4 do pré-registro)')
    prev = {(1.07, 0.355): 'S', (1.29, 0.35): 'S', (1.367, 0.2): 'S', (1.45, 0.2): 'S', (1.55, 0.1325): 'S', (1.633, 0.145): 'S',
            (1.07, 0.36): 'D', (1.29, 0.355): 'D', (1.367, 0.21): 'D', (1.45, 0.21): 'D', (1.55, 0.135): 'D', (1.633, 0.1475): 'D',
            (1.07, 0.3575): 'S', (1.45, 0.205): 'S'}
    certas = [k for k, x in prev.items() if cl[k] == x]
    out(f'  {len(certas)} de {len(prev)} certas' + ''.join(
        f'\n  ERRADA: b = {v(b, 3)}, p = {v(p)}: previsto {x}, saiu {cl[(b, p)]}' for (b, p), x in prev.items() if cl[(b, p)] != x))
    out('  sem previsão: ' + ', '.join(f'b = {v(b, 3)}, p = {v(p)}: {cl[(b, p)]}' for b, p in cl if (b, p) not in prev))
    with open(os.path.join(AQUI, 'resultados_verificacao', 'analise_teste7.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(LINHAS) + '\n')
    print('\n  [gravado] resultados_verificacao/analise_teste7.txt')


if __name__ == '__main__':
    main()
