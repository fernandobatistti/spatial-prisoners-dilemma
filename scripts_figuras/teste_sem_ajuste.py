"""
Teste sem ajuste do limiar dinâmico (Apêndice A, "Um teste sem ajuste") — sensibilidade ao
critério.

    python teste_sem_ajuste.py

Lê os JSON do Experimento A (limiar_dinamico_v3_moore1_eps1e-05_n09/) e NÃO simula nada.
Usa as funções de fig_5_01_03_limiar_dinamico.py (carregar, cruzamento, meia_altura,
extrapolar) para recalcular a estimativa pontual de p*_c sem bootstrap; leva poucos segundos.

O teste
-------
Pela definição de p*_c, a p fixo, P_alc(p, L) satura com L abaixo do limiar e decai para zero
acima dele. Classifica-se cada p da grade comparando P_alc entre os dois maiores tamanhos
(L = 201 e 401); o limiar fica entre o último p que "satura" e o primeiro que "decai".
O teste não usa ajuste nem modelo de escala, mas PRECISA de um critério para "satura": com 100
e 50 sementes, P_alc(401) quase nunca é exatamente igual a P_alc(201). O texto da dissertação
não declara esse critério; este script aplica quatro, fixados de antemão:

  razao_0.95   satura se P(401) / P(201) >= 0,95
  wilson_z1    satura se os intervalos de Wilson (z = 1, ~68 %) de P(201) e P(401) se sobrepõem
  dif_2sigma   satura se P(201) - P(401) <= 0 ou < 2 sigma, sigma^2 = P1(1-P1)/n1 + P2(1-P2)/n2
  dif_1sigma   idem, com 1 sigma
  (em todos: se P(201) = 0, o ponto "decai")

e duas convenções para os indecisos, aplicadas de forma COERENTE (em todos os p e também na
estimativa de p*_c com que o intervalo é comparado):
  ancorados  indeciso conta como não alcance (convenção da Tabela 5.1);
  alcance    indeciso conta como alcance (a coluna "indec=alc" da Tabela 5.1).

Saída: imprime e grava resultados_verificacao/teste_sem_ajuste.txt, com
  - a estimativa pontual de p*_c em cada b (deve coincidir com a Tabela 5.1);
  - para cada critério e convenção: o intervalo (último que satura, primeiro que decai) e se
    ele contém p*_c; o total de b em que contém; e marca "não monotônico" quando, depois do
    primeiro "decai", algum p volta a "saturar";
  - o detalhe de P_alc(201) e P_alc(401) em b = 1,633 (o caso discutido no texto).
"""
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import fig_5_01_03_limiar_dinamico as F      # só as funções; o __main__ do script não roda

SAIDA = os.path.join(AQUI, 'resultados_verificacao')
L_MENOR, L_MAIOR = 201, 401
linhas = []


def out(s=''):
    print(s)
    linhas.append(s)


def wilson(k, n, z=1.0):
    if n == 0:
        return 0.0, 0.0
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def satura_razao(a1, a2):
    return a2.mean() / a1.mean() >= 0.95


def satura_wilson(a1, a2):
    lo1, _ = wilson(a1.sum(), len(a1))
    _, hi2 = wilson(a2.sum(), len(a2))
    return hi2 >= lo1


def _sigma(a1, a2):
    p1, p2 = a1.mean(), a2.mean()
    return np.sqrt(p1 * (1 - p1) / len(a1) + p2 * (1 - p2) / len(a2))


def satura_2s(a1, a2):
    # "<=" na primeira condição: com P(201) = P(401) = 1 tem-se sigma = 0 e o ponto satura
    dif = a1.mean() - a2.mean()
    return dif <= 0 or dif < 2 * _sigma(a1, a2)


def satura_1s(a1, a2):
    dif = a1.mean() - a2.mean()
    return dif <= 0 or dif < 1 * _sigma(a1, a2)


CRITERIOS = {'razao_0.95': satura_razao, 'wilson_z1': satura_wilson,
             'dif_2sigma': satura_2s, 'dif_1sigma': satura_1s}


def alvo(a, indec_alc):
    a = np.asarray(a)
    return ((a == 1) | ((a == 2) & indec_alc)).astype(float)


def estimativa_pc(d, indec_alc):
    """Ponto médio entre o cruzamento do território (dois maiores L) e a extrapolação de
    p_1/2(L) — o mesmo estimador da Tabela 5.1, sem o bootstrap."""
    ps, Ls = d['ps'], d['Ls']
    if all(alvo(d['alc'][(L, p)], indec_alc).sum() == 0 for L in Ls for p in ps):
        return 0.0
    y = [F.meia_altura(ps, [alvo(d['alc'][(L, p)], indec_alc).mean() for p in ps]) for L in Ls]
    sup = F.extrapolar(Ls, y)[0]
    inf = F.cruzamento(ps, [np.mean(d['frac'][(Ls[-2], p)]) for p in ps],
                       [np.mean(d['frac'][(Ls[-1], p)]) for p in ps])
    return 0.5 * (inf + sup)


def classificar(d, crit, indec_alc):
    cl = []
    for p in d['ps']:
        a1 = alvo(d['alc'][(L_MENOR, p)], indec_alc)
        a2 = alvo(d['alc'][(L_MAIOR, p)], indec_alc)
        s = (a1.sum() > 0) and bool(crit(a1, a2))
        cl.append((p, 'S' if s else 'D'))
    ult_s = prim_d = None
    for p, c in cl:
        if prim_d is None and c == 'S':
            ult_s = p
        elif prim_d is None and c == 'D' and ult_s is not None:
            prim_d = p
    nao_mono = prim_d is not None and any(c == 'S' and p > prim_d for p, c in cl)
    return ult_s, prim_d, nao_mono


def main():
    dados = F.carregar(F.PASTA)
    bs = [b for b in sorted(dados) if any((np.asarray(v) == 1).any() for v in dados[b]['alc'].values())]
    pcs = {(b, ia): estimativa_pc(dados[b], ia) for b in bs for ia in (False, True)}

    out('=' * 100)
    out('TESTE SEM AJUSTE — classificação de cada p por saturação/decaimento de P_alc entre '
        f'L = {L_MENOR} e L = {L_MAIOR}')
    out('=' * 100)
    out('estimativa pontual de p*_c (deve coincidir com a Tabela 5.1):')
    for b in bs:
        out(f'  b = {b:<6}: {pcs[(b, False)]:.4f}   (indecisos como alcance: {pcs[(b, True)]:.4f})')

    for nome, crit in CRITERIOS.items():
        for ia in (False, True):
            conv = 'indecisos = alcance' if ia else 'indecisos = ancorados'
            out('')
            out(f'--- critério {nome} | {conv} ' + '-' * 40)
            ok = 0
            for b in bs:
                us, pd_, nm = classificar(dados[b], crit, ia)
                pc = pcs[(b, ia)]
                dentro = us is not None and pd_ is not None and us < pc < pd_
                ok += dentro
                iv = f'({us:.2f}; {pd_:.2f})' if (us is not None and pd_ is not None) else '(sem intervalo)'
                out(f'  b = {b:<6} intervalo {iv:>15}  p*_c = {pc:.4f}  '
                    f'{"contém" if dentro else "NÃO contém"}' + ('   [não monotônico]' if nm else ''))
            out(f'  => contém p*_c em {ok} de {len(bs)} valores de b')

    out('')
    out('detalhe em b = 1,633 (P_alc com indecisos como ancorados | como alcance):')
    d = dados[min(bs, key=lambda x: abs(x - 1.633))]
    for p in d['ps']:
        x1 = np.asarray(d['alc'][(L_MENOR, p)])
        x2 = np.asarray(d['alc'][(L_MAIOR, p)])
        out(f'  p = {p:.2f}:  L={L_MENOR}: {alvo(x1, False).mean():.2f} | {alvo(x1, True).mean():.2f}'
            f'   L={L_MAIOR}: {alvo(x2, False).mean():.2f} | {alvo(x2, True).mean():.2f}'
            f'   indecisos: {int((x1 == 2).sum())} e {int((x2 == 2).sum())}')
    out('=' * 100)

    os.makedirs(SAIDA, exist_ok=True)
    with open(os.path.join(SAIDA, 'teste_sem_ajuste.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f'\n  -> {os.path.join(SAIDA, "teste_sem_ajuste.txt")}')


if __name__ == '__main__':
    main()
