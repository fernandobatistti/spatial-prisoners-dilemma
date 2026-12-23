#!/usr/bin/env python3
"""
cota_suporte.py — uma cota superior do limiar dinâmico SEM AJUSTE: o maior p da grade em que alguma
colônia ainda alcança a borda (ideia do Fernando, 10/12/2026). NÃO SIMULA: lê os dados já gravados e
leva segundos.

    cd scripts_figuras
    python cota_suporte.py

Lê (os que existirem):
  limiar_dinamico_v3_moore1_eps1e-05_n09/resultados_b*.json         Tabela 5.1: L = 51 a 401, teto 3000
  limiar_dinamico_L801_moore1_eps1e-05_n09/resultados_L801.jsonl    Seção 5.1.7: L = 801, teto 6000
  testes_estresse_moore1_eps1e-05_n09/resultados.jsonl              Testes 1 e 2: L = 801 e 1601
  testes_degraus_moore1_eps1e-05_n09/resultados.jsonl               Teste 4: L = 401, 801 e 1601
A mesma realização (b, L, p, semente) pode aparecer em mais de uma fonte; fica a de teto maior (com o
mesmo teto, o desfecho tem de ser o mesmo, e o programa confere).

O QUE CALCULA, para cada b e cada L:
  A, I, T = quantas das N realizações de cada p alcançaram, seguem indecisas no teto e travaram.
  p0(L) = o menor p da grade a partir do qual NENHUMA realização alcança, nele e em todos os p
          acima dele na grade (assim, um zero isolado por flutuação não conta). Em duas convenções:
    - convenção da Tabela 5.1 (indecisas = travadas): só A. Vale como cota se o teto for longo o
      bastante (Eq. A.86 do Apêndice A.11.3.2).
    - sem teto (indecisas = possível alcance): A + I. Vale para QUALQUER teto: 'travou' é extinção ou
      estado repetido (rodada_janela.py), definitivo numa dinâmica determinística, de modo que
      P(alcança ou indecisa) >= P_alc(teto infinito) >= P_inf.
  Com 0 de n, P_alc(p0) <= 1 - 0,05^(1/n) com 95% de confiança, e, como P_alc >= P_inf, o parâmetro de
  ordem em p0 fica abaixo desse número. Não é P_inf = 0 (em tamanho finito, nenhum p tem P_alc = 0
  exato: a rede sem buracos tem probabilidade (1-p)^(L^2) e deixa a colônia invadir para b < 5/3);
  a última parte da saída mostra quão abaixo do limiar um P_inf tão pequeno pode estar.

19/12/2026: a calibração da última parte passa a usar o p*_c de b = 1,07 da Tabela 5.1, com sete
tamanhos, lido de resultados_verificacao/tabelas_limiar.json (gravado por tabelas_limiar.py); sem o
arquivo, usa o de seis tamanhos, 0,3597, como antes. As cotas p0 por tamanho continuam as dos dados
lidos acima, até L = 1601; as de sete tamanhos, que entram no texto, saem de tabelas_limiar.py.

23/12/2026: a última parte dá também quanto o limiar pode ficar ACIMA da cota de sete tamanhos de b = 1,07. A
conta anterior punha o limiar na estimativa de ponto, que fica abaixo da cota, e por isso não respondia a
essa pergunta. Se P_inf vale ε na cota p0 e segue a mesma lei, p*_c - p0 = (p0 - p_ref) r / (1 - r), com
r = (ε/P_ref)^(1/β). As linhas antigas da saída não mudam.

Grava resultados_verificacao/cota_suporte.txt.
"""
import collections
import glob
import json
import math
import os
import re
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA_V3 = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')
ARQ_801 = os.path.join(AQUI, 'limiar_dinamico_L801_moore1_eps1e-05_n09', 'resultados_L801.jsonl')
ARQ_EST = os.path.join(AQUI, 'testes_estresse_moore1_eps1e-05_n09', 'resultados.jsonl')
ARQ_T4 = os.path.join(AQUI, 'testes_degraus_moore1_eps1e-05_n09', 'resultados.jsonl')
SAIDA = os.path.join(AQUI, 'resultados_verificacao', 'cota_suporte.txt')
CONF = 0.95

# Para comparar (não entram no cálculo): valores das tabelas da dissertação.
# Tabela 5.1 (quatro tamanhos): p*_c e barra; cruzamento entre L = 201 e 401.
TAB51 = {1.07: (0.356, 0.008, 0.350), 1.155: (0.356, 0.008, 0.350), 1.183: (0.356, 0.008, 0.350),
         1.225: (0.356, 0.007, 0.350), 1.24: (0.356, 0.007, 0.350), 1.29: (0.347, 0.006, 0.344),
         1.367: (0.203, 0.010, 0.195), 1.45: (0.208, 0.011, 0.200), 1.55: (0.131, 0.006, 0.127),
         1.633: (0.140, 0.006, 0.136)}
# Tabelas 5.7 e 5.10 (seis tamanhos): p*_c e barra; cruzamento entre L = 801 e 1601.
SEIS = {1.07: (0.3597, 0.0016, 0.3588), 1.29: (0.3521, 0.0011, 0.3519), 1.367: (0.2060, 0.0032, 0.2037),
        1.45: (0.2086, 0.0039, 0.2054), 1.55: (0.1331, 0.0013, 0.1334), 1.633: (0.1450, 0.0012, 0.1457)}

linhas = []


def out(s=''):
    print(s)
    linhas.append(s)


def chave_b(b):
    return round(float(b), 4)


def u95(n):
    """Limite superior unilateral de 95% para 0 sucessos em n (Clopper-Pearson)."""
    return 1.0 - (1.0 - CONF) ** (1.0 / n) if n > 0 else float('nan')


def carregar():
    """R[(b, L, p)][s] = (alc, teto, fonte)."""
    R = collections.defaultdict(dict)
    conflitos = []
    usadas = []

    def por(b, L, p, s, alc, teto, fonte):
        k = (chave_b(b), int(L), round(float(p), 4))
        velho = R[k].get(s)
        if velho is None or teto > velho[1]:
            R[k][s] = (int(alc), int(teto), fonte)
        elif teto == velho[1] and int(alc) != velho[0]:
            conflitos.append((k, s, velho, (alc, teto, fonte)))

    arqs = sorted(glob.glob(os.path.join(PASTA_V3, 'resultados_b*.json')))
    for arq in arqs:
        m = re.search(r'resultados_b([0-9.]+)\.json$', os.path.basename(arq))
        b = float(m.group(1))
        d = json.load(open(arq, encoding='utf-8'))
        for k, e in d.items():
            if k.startswith('_'):
                continue
            for s, a in enumerate(e['alc']):
                por(b, e['L'], e['p'], s, a, 3000, 'Tabela 5.1')
    if arqs:
        usadas.append(f'Tabela 5.1: {len(arqs)} arquivos em {os.path.basename(PASTA_V3)}')
    for arq, nome in ((ARQ_801, 'L = 801 (5.1.7)'), (ARQ_EST, 'Testes 1 e 2'), (ARQ_T4, 'Teste 4')):
        if not os.path.exists(arq):
            continue
        n = 0
        for linha in open(arq, encoding='utf-8'):
            if not linha.strip():
                continue
            r = json.loads(linha)
            if arq == ARQ_801:
                teto = 6000
            elif arq == ARQ_EST:
                teto = 20000 if r.get('parte') == 2 else (12000 if r['L'] == 1601 else 6000)
            else:
                teto = int(r['teto'])
            por(r['b'], r['L'], r['p'], int(r['s']), r['alc'], teto, nome)
            n += 1
        usadas.append(f'{nome}: {n} realizações em {os.path.relpath(arq, AQUI)}')
    return R, conflitos, usadas


def p0(grade, conta):
    """Menor p da grade a partir do qual conta(p) == 0 nele e em todos os p acima. None se o maior p da
    grade ainda tem conta > 0."""
    res = None
    for p in reversed(grade):
        if conta[p] == 0:
            res = p
        else:
            break
    return res


def fmt(x, casas=3):
    return '   —  ' if x is None else f'{x:.{casas}f}'


def main():
    R, conflitos, usadas = carregar()
    if not R:
        sys.exit('[ERRO] nenhum dado encontrado: rode na pasta scripts_figuras')
    out('COTA SUPERIOR SEM AJUSTE: O MAIOR p EM QUE ALGUMA COLÔNIA AINDA ALCANÇA A BORDA')
    out('(não simula; dados lidos:)')
    for u in usadas:
        out('  ' + u)
    if conflitos:
        out(f'\n[ATENÇÃO] {len(conflitos)} realizações com o mesmo teto e desfechos diferentes entre fontes;'
            ' as primeiras:')
        for c in conflitos[:5]:
            out(f'  {c}')
    porb = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (b, L, p), regs in R.items():
        porb[b][L][p] = regs

    resumo = {}
    for b in sorted(porb):
        out('\n' + '=' * 100)
        out(f'b = {b}')
        out('=' * 100)
        out(f"  {'':>5} | {'':>24} | {'indecisas = travadas':^26} | {'sem teto (A + I)':^26} |")
        out(f"  {'L':>5} | {'grade de p (passo)':>24} | {'último p':>9} {'p0':>6} {'P ≤ (95%)':>9} | "
            f"{'último p':>9} {'p0':>6} {'P ≤ (95%)':>9} | {'tetos':>12}")
        out(f"  {'':>5} | {'':>24} | {'com A>0':>9} {'':>6} {'':>9} | {'com A+I>0':>9} {'':>6} {'':>9} |")
        p0s = {'tab': {}, 'sem': {}}
        for L in sorted(porb[b]):
            pts = porb[b][L]
            grade = sorted(pts)
            A = {p: sum(1 for a, _, _ in pts[p].values() if a == 1) for p in grade}
            I = {p: sum(1 for a, _, _ in pts[p].values() if a == 2) for p in grade}
            n = {p: len(pts[p]) for p in grade}
            tetos = sorted({t for p in grade for _, t, _ in pts[p].values()})
            AI = {p: A[p] + I[p] for p in grade}
            q_tab, q_sem = p0(grade, A), p0(grade, AI)
            ult_a = max([p for p in grade if A[p] > 0], default=None)
            ult_ai = max([p for p in grade if AI[p] > 0], default=None)
            passo = min((y - x for x, y in zip(grade, grade[1:])), default=float('nan'))
            g = f'{grade[0]:.3f}–{grade[-1]:.3f} ({passo:.4f})' if len(grade) > 1 else f'{grade[0]:.3f}'
            out(f"  {L:5d} | {g:>24} | {fmt(ult_a):>9} {fmt(q_tab):>6} "
                f"{(f'{u95(n[q_tab]):.4f}' if q_tab is not None else '—'):>9} | {fmt(ult_ai):>9} "
                f"{fmt(q_sem):>6} {(f'{u95(n[q_sem]):.4f}' if q_sem is not None else '—'):>9} | "
                f"{','.join(str(t) for t in tetos):>12}")
            if q_tab is not None:
                p0s['tab'][L] = q_tab
            if q_sem is not None:
                p0s['sem'][L] = q_sem
            # a cauda: os quatro maiores p da grade
            cauda = grade[-4:]
            out('        cauda: ' + '; '.join(f'p={p:.3f}: A={A[p]} I={I[p]} n={n[p]}' for p in cauda))
            incompletos = [p for p in grade if n[p] < 400]
            if incompletos:
                out(f'        [atenção] pontos com menos de 400 realizações: '
                    + ', '.join(f'{p:.3f} ({n[p]})' for p in incompletos))
        alcances = sum(1 for L in porb[b] for p in porb[b][L] for a, _, _ in porb[b][L][p].values() if a == 1)
        if alcances == 0:
            out('  nenhuma realização alcança a borda em nenhum p nem L: sem invasão (não há cota a dar)')
            continue
        for conv, nome in (('tab', 'indecisas = travadas (convenção da Tabela 5.1)'),
                           ('sem', 'sem teto (indecisas = possível alcance)')):
            d = p0s[conv]
            if not d:
                out(f'  {nome}: nenhum tamanho dá cota (a grade termina com alcance ou indecisas)')
                continue
            Lmin = min(d, key=lambda L: (d[L], -L))
            seq = [d[L] for L in sorted(d)]
            cresce = [(L1, L2) for (L1, L2) in zip(sorted(d), sorted(d)[1:]) if d[L2] > d[L1] + 1e-9]
            out(f'  {nome}: menor p0 = {d[Lmin]:.3f} (L = {Lmin}); p0 por L: '
                + ', '.join(f'{L}: {d[L]:.3f}' for L in sorted(d))
                + ('; p0 nunca cresce com L' if not cresce else
                   '; p0 CRESCE com L em ' + ', '.join(f'{a}→{c}' for a, c in cresce)))
            resumo.setdefault(b, {})[conv] = (d[Lmin], Lmin)

    out('\n' + '=' * 100)
    out('A COTA CONTRA AS ESTIMATIVAS PUBLICADAS (valores das Tabelas 5.1, 5.7 e 5.10, só para comparar)')
    out('=' * 100)
    out(f"  {'b':>6} | {'p0 trav.':>10} {'p0 s/teto':>10} | {'p*_c (4 tam.)':>15} {'cabe?':>6} | "
        f"{'p*_c (6 tam.)':>16} {'cabe?':>6} | {'cruzamento':>10} {'largura':>8}")
    for b in sorted(resumo):
        if b not in TAB51 and b not in SEIS:
            continue
        q_tab = resumo[b].get('tab', (None, None))[0]
        q_sem = resumo[b].get('sem', (None, None))[0]
        lin = f'  {b:6.3f} | {fmt(q_tab):>10} {fmt(q_sem):>10} | '
        if b in TAB51:
            pc, br, _ = TAB51[b]
            ok = '—' if q_tab is None else ('sim' if pc + br <= q_tab + 1e-9 else 'NÃO')
            lin += f'{pc:.3f} ± {br:.3f}'.rjust(15) + f' {ok:>6} | '
        else:
            lin += f"{'':>15} {'':>6} | "
        if b in SEIS:
            pc, br, cz = SEIS[b]
            ok = '—' if q_tab is None else ('sim' if pc + br <= q_tab + 1e-9 else 'NÃO')
            larg = '—' if q_tab is None else f'{q_tab - cz:.4f}'
            lin += f'{pc:.4f} ± {br:.4f}'.rjust(16) + f' {ok:>6} | {cz:10.4f} {larg:>8}'
        elif b in TAB51:
            cz = TAB51[b][2]
            larg = '—' if q_tab is None else f'{q_tab - cz:.4f}'
            lin += f"{'':>16} {'':>6} | {cz:10.3f} {larg:>8}"
        out(lin)
    out('  p0: o menor entre os tamanhos. "cabe?": p*_c mais a barra fica abaixo do p0 com as indecisas como')
    out('  travadas. Cruzamento: o do maior par de tamanhos (801 e 1601 com seis tamanhos; 201 e 401 com quatro);')
    out('  largura = p0 − cruzamento, a largura do intervalo sem ajuste [cruzamento, p0].')

    out('\n' + '=' * 100)
    out('QUÃO ABAIXO DO LIMIAR PODE ESTAR UM P_inf PEQUENO (calibração do Apêndice A.11.3.2, b = 1,07)')
    out('=' * 100)
    p_ref, P_ref, pc, fonte = 0.34, 0.98, 0.3597, 'seis tamanhos, Tabela 5.7 antiga'
    p0_7, fonte_p0 = 0.37, 'seis tamanhos'
    arq = os.path.join(AQUI, 'resultados_verificacao', 'tabelas_limiar.json')
    if os.path.exists(arq):
        J = json.load(open(arq, encoding='utf-8'))['b']['1.07']
        pc, fonte = J['ponto'], 'sete tamanhos, Tabela 5.1'
        p0_7, fonte_p0 = J['cota'], 'sete tamanhos, Tabela 5.1'
    out('  Se P_inf = A (p*_c − p)^β, o ponto em que P_inf vale ε fica a d(ε) = (p*_c − p_ref)·[P_ref/ε]^(−1/β)')
    out(f'  abaixo do limiar. Calibração: P_inf(0,34) ≈ 0,98 e p*_c = {pc:.4f} ({fonte}). ε = 1/2 é a meia')
    out('  altura; ε = limite de 95% de 0 em 400 é a cota deste programa.')
    eps = (('meia altura, ε = 1/2', 0.5), (f'cota, ε = {u95(400):.4f}', u95(400)))
    out(f"  {'β':>7} | " + ' | '.join(f'{n:>26}' for n, _ in eps))
    for nome_b, beta in (('5/36', 5 / 36), ('1/2', 0.5), ('1', 1.0), ('2', 2.0)):
        vals = [(pc - p_ref) * (P_ref / e) ** (-1.0 / beta) for _, e in eps]
        out(f'  {nome_b:>7} | ' + ' | '.join(f'{v:26.2e}' for v in vals))
    out(f'\n  Quanto o limiar pode ficar ACIMA da cota: se P_inf vale ε = {u95(400):.4f} em p0 = {p0_7:.4f} ({fonte_p0})')
    out('  e segue a mesma lei, p*_c − p0 = (p0 − p_ref)·r/(1 − r), com r = (ε/P_ref)^(1/β).')
    out(f"  {'β':>7} | {'p*_c − p0':>26}")
    for nome_b, beta in (('5/36', 5 / 36), ('1/2', 0.5), ('1', 1.0), ('2', 2.0)):
        r = (u95(400) / P_ref) ** (1.0 / beta)
        out(f'  {nome_b:>7} | {(p0_7 - p_ref) * r / (1 - r):26.2e}')
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    with open(SAIDA, 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f'\n[gravado] {SAIDA}')


if __name__ == '__main__':
    main()
