"""
analise_teste5.py — análise do Teste 5 (a cota sem ajuste e as causas da inversão). Não simula nada. As
regras de decisão estão no pré-registro (claude/preregistro_teste5.md; cópia em
_revisao_2026-12-10_teste5/PREREGISTRO_teste5.md, 10/12/2026), escritas antes de existir qualquer dado
novo; este script só as aplica.

    python analise_teste5.py --previsoes   # ANTES de rodar: guarda as previsões de p_1/2(3201) e os valores
                                           # de antes (minutos)
    python analise_teste5.py               # depois: tudo o que houver (A, B, C; D, se houver)

Lê (os que existirem):
  limiar_dinamico_v3_moore1_eps1e-05_n09/resultados_b*.json          Tabela 5.1 (L = 51 a 401)
  limiar_dinamico_L801_moore1_eps1e-05_n09/resultados_L801.jsonl     L = 801 em b = 1,07 e 1,29
  testes_estresse_moore1_eps1e-05_n09/resultados.jsonl               Teste 1 (a parte 2, 7/5, não entra)
  testes_degraus_moore1_eps1e-05_n09/resultados.jsonl                Teste 4
  teste5_moore1_eps1e-05_n09/resultados.jsonl                        Teste 5 (teste5.py)
Usa os estimadores de sempre (colchete, meia altura e bootstrap de analise_testes_degraus.py, que usa os de
fig_5_01_03_limiar_dinamico.py), sem mudar nenhum. Tetos proporcionais a L nas estimativas: 3000 até
L = 401, 6000 em 801, 12 000 em 1601, 24 000 em 3201; indecisos como não alcance (convenção da Tabela
5.1). A cota p0 usa o estado final de cada realização, como cota_suporte.py.

Grava resultados_verificacao/teste5.txt; as previsões, com data e hora, em previsoes_teste5.json (na
primeira vez; nas seguintes, confere que saem iguais); e a grade da Parte D em grade_3201_teste5.json,
na primeira vez que roda com as Partes A e B completas.
"""
import collections
import io
import json
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import analise_testes_degraus as ATD  # noqa: E402  (só as funções; o main dele não roda)

F = ATD.F
PASTA_A = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')
ARQ_801 = os.path.join(AQUI, 'limiar_dinamico_L801_moore1_eps1e-05_n09', 'resultados_L801.jsonl')
ARQ_EST = os.path.join(AQUI, 'testes_estresse_moore1_eps1e-05_n09', 'resultados.jsonl')
ARQ_T4 = os.path.join(AQUI, 'testes_degraus_moore1_eps1e-05_n09', 'resultados.jsonl')
ARQ_T5 = os.path.join(AQUI, 'teste5_moore1_eps1e-05_n09', 'resultados.jsonl')
VERIF = os.path.join(AQUI, 'resultados_verificacao')
ARQ_PREV = os.path.join(VERIF, 'previsoes_teste5.json')
ARQ_GRADE_D = os.path.join(VERIF, 'grade_3201_teste5.json')
N = 400
BS = (1.07, 1.29, 1.367, 1.45, 1.55, 1.633)
SEIS = (51, 101, 201, 401, 801, 1601)
SETE = SEIS + (3201,)
TETOS = {3201: 24000}
MIN_SEMENTES_D = 200
Z_MAX = 2.0
P_C = 0.592746
# Fixado no pré-registro: valores publicados (Tabelas 5.7 e 5.10), para conferir a reprodução
PUBLICADO = {1.07: (0.3588, 0.3607), 1.29: (0.3519, 0.3523), 1.367: (0.2037, 0.2083),
             1.45: (0.2054, 0.2118), 1.55: (0.1334, 0.1328), 1.633: (0.1457, 0.1443)}
PONTOS_A = {1.07: [0.3675], 1.29: [0.365, 0.370, 0.375, 0.380], 1.367: [0.2225, 0.225, 0.2275],
            1.45: [0.2225, 0.225, 0.2275], 1.55: [0.1425, 0.145, 0.1475], 1.633: [0.1525, 0.155, 0.1575]}
PONTOS_B = {1.55: [0.1325, 0.135, 0.1375], 1.633: [0.1425, 0.145, 0.1475]}

buf = io.StringIO()


def out(s=''):
    print(s, flush=True)
    buf.write(s + '\n')


def f4(v):
    return '   n/d' if v is None or not np.isfinite(v) else f'{v:.4f}'


# ==============================================================================
# LEITURA: D[b][L][p] como em analise_testes_degraus.carregar; C = Parte C, à parte
# ==============================================================================
def _ponto(regs, teto, fonte):
    ms = sorted(int(m) for m in regs[0].get('marcos', {}))
    e = dict(alc=np.full(N, -1), frac=np.full(N, np.nan), t=np.full(N, -1), teto=teto,
             marcos={m: (np.full(N, -1), np.full(N, np.nan)) for m in ms}, fonte=fonte, seg=np.full(N, np.nan))
    for r in regs:
        s = int(r['s'])
        e['alc'][s], e['frac'][s], e['t'][s] = r['alc'], r['frac'], r['t']
        e['seg'][s] = r.get('seg', np.nan)
        for m in ms:
            c, fr = r['marcos'][str(m)]
            e['marcos'][m][0][s], e['marcos'][m][1][s] = c, fr
    return e


def _linhas(arq):
    if os.path.exists(arq):
        for linha in open(arq, encoding='utf-8'):
            if linha.strip():
                yield json.loads(linha)


def carregar(com_t5=True):
    D = {b: collections.defaultdict(dict) for b in BS}
    for b in BS:
        arq = os.path.join(PASTA_A, f'resultados_b{b:.4f}.json')
        if not os.path.exists(arq):
            sys.exit(f'[ERRO] não achei {arq}')
        for k, e in json.load(open(arq, encoding='utf-8')).items():
            if not k.startswith('_'):
                D[b][e['L']][round(e['p'], 4)] = dict(alc=np.array(e['alc']), frac=np.array(e['frac'], float),
                                                      t=np.array(e['t']), teto=3000, marcos={},
                                                      fonte='Tabela 5.1', seg=np.full(N, np.nan))
    fontes = [(ARQ_801, 'L801'), (ARQ_EST, 'Teste 1'), (ARQ_T4, 'Teste 4')]
    if com_t5:
        fontes.append((ARQ_T5, 'Teste 5'))
    C = collections.defaultdict(dict)
    for arq, fonte in fontes:
        grupos = collections.defaultdict(list)
        for r in _linhas(arq):
            b = round(float(r['b']), 4)
            if b not in D:
                continue
            if fonte == 'Teste 1' and r.get('parte') != 1:
                continue
            if fonte == 'Teste 5' and r['parte'] == 'C':
                C[(b, r['L'], round(r['p'], 4))][int(r['s'])] = r
                continue
            if fonte == 'Teste 5' and r['parte'] == 'T':
                continue
            grupos[(b, r['L'], round(r['p'], 4))].append(r)
        for (b, L, p), regs in grupos.items():
            if p in D[b][L]:
                sys.exit(f'[ERRO] ponto repetido entre {D[b][L][p]["fonte"]} e {fonte}: b = {b}, L = {L}, p = {p}')
            if 'teto' in regs[0]:
                teto = int(regs[0]['teto'])
            else:
                teto = 6000 if L == 801 else 12000
            D[b][L][p] = _ponto(regs, teto, fonte)
    return D, C


def sementes(e):
    return int((e['alc'] >= 0).sum())


def completo(Db, L, ps):
    return all(p in Db[L] and sementes(Db[L][p]) == N for p in ps)


# ==============================================================================
# A COTA SEM AJUSTE (como cota_suporte.py: estado final de cada realização)
# ==============================================================================
def u95(n):
    return 1.0 - 0.05 ** (1.0 / n) if n > 0 else float('nan')


def p0_de(Db_L, conv, troca=None):
    """Menor p da grade a partir do qual nenhuma realização alcança (conv='trav') ou nenhuma alcança nem
    segue indecisa (conv='sem'), nele e em todos os p acima. troca: {p: {s: alc}} substitui desfechos."""
    res, n_res = None, None
    for p in sorted(Db_L, reverse=True):
        a = Db_L[p]['alc'].copy()
        if troca and p in troca:
            for s, c in troca[p].items():
                a[s] = c
        conta = (a == 1).sum() if conv == 'trav' else ((a == 1) | (a == 2)).sum()
        if conta == 0:
            res, n_res = p, int((a >= 0).sum())
        else:
            break
    return res, n_res


def tabela_cota(D, troca_c=None, titulo=''):
    out(titulo)
    out(f"  {'b':>6} | {'p0 por L (indecisas = travadas)':>58} | {'menor':>7} | {'sem teto':>8} | {'p_c - p0':>8}")
    res = {}
    for b in BS:
        pt, ps_ = {}, {}
        for L in sorted(D[b]):
            q, n = p0_de(D[b][L], 'trav')
            if q is not None:
                pt[L] = (q, n)
            tr = troca_c.get(b, {}).get(L) if troca_c else None
            q2, n2 = p0_de(D[b][L], 'sem', tr)
            if q2 is not None:
                ps_[L] = (q2, n2)
        mt = min(pt.items(), key=lambda kv: (kv[1][0], -kv[0])) if pt else None
        ms = min(ps_.items(), key=lambda kv: (kv[1][0], -kv[0])) if ps_ else None
        txt = ', '.join(f'{L}: {v[0]:.4f}' for L, v in sorted(pt.items()))
        out(f"  {b:6.3f} | {txt:>58} | {(f'{mt[1][0]:.4f}' if mt else 'n/d'):>7} | "
            f"{(f'{ms[1][0]:.4f}' if ms else 'n/d'):>8} | {(f'{P_C - mt[1][0]:.4f}' if mt else 'n/d'):>8}")
        res[b] = dict(trav=mt[1][0] if mt else None, L_trav=mt[0] if mt else None,
                      n_trav=mt[1][1] if mt else None, sem=ms[1][0] if ms else None,
                      L_sem=ms[0] if ms else None, por_L={L: v[0] for L, v in pt.items()})
    out('  p0 é o primeiro p a partir do qual nenhuma das n realizações alcança; ali, P_alc <= 1 - 0,05^(1/n) '
        '(0,0075 com n = 400) com 95%.')
    return res


# ==============================================================================
# O COLCHETE (estimadores de sempre)
# ==============================================================================
def colchete(b, D, Ls, prever=None, codigo=0, tetos=None):
    t = dict(TETOS)
    t.update(tetos or {})
    return ATD.colchete(b, D, list(Ls), tetos=t, prever=prever, codigo=codigo)


def linha_colchete(rotulo, r):
    inv = r['cz'] - r['sup'] if r['cz'] is not None and np.isfinite(r['sup']) else np.nan
    estado = ('vale' if inv < 0 else 'INVERTIDO') if np.isfinite(inv) else 'n/d'
    out(f"  {rotulo:<34} cruzamento {f4(r['cz'])}  extrapolação {f4(r['sup'])}  p*_c {f4(r['pc'])} ± "
        f"{f4(r.get('barra', np.nan))}  (estatística {f4(r.get('estat', np.nan))})  colchete {estado}"
        + (f' por {inv:.4f}' if np.isfinite(inv) and inv > 0 else ''))
    return inv


def regra_inversao(inv, estat):
    if not np.isfinite(inv):
        return 'n/d'
    if inv <= 0:
        return 'DESAPARECE (o colchete vale)'
    if inv > estat:
        return 'PERSISTE (maior que a parte estatística)'
    return 'INDETERMINADA (invertido, mas dentro da parte estatística)'


# ==============================================================================
# PREVISÕES (antes de qualquer dado do Teste 5)
# ==============================================================================
def previsoes():
    D0, _ = carregar(com_t5=False)
    out('PREVISÕES DO TESTE 5 (só com os dados de antes: Tabela 5.1, L801, Teste 1 e Teste 4)')
    out('=' * 100)
    out('Reprodução dos valores publicados de seis tamanhos (Tabelas 5.7 e 5.10):')
    prev = {}
    for i, b in enumerate(BS):
        r = colchete(b, D0, SEIS, prever=3201, codigo=500 + i)
        cz_pub, sup_pub = PUBLICADO[b]
        igual = r['cz'] is not None and abs(r['cz'] - cz_pub) < 5e-5 and abs(r['sup'] - sup_pub) < 5e-5
        linha_colchete(f'b = {b} (seis tamanhos)', r)
        out(f"      publicado: {cz_pub:.4f} e {sup_pub:.4f} -> {'IGUAL' if igual else 'DIFERENTE'}; "
            f"previsão de p_1/2(3201) = {f4(r.get('prev', np.nan))} (68%: {f4(r['prev_banda'][0])} a "
            f"{f4(r['prev_banda'][1])})")
        prev[str(b)] = dict(prev=r.get('prev'), banda=list(r['prev_banda']), cz6=r['cz'], sup6=r['sup'],
                            pc6=r['pc'], barra6=r.get('barra'), estat6=r.get('estat'))
    out()
    cota = tabela_cota(D0, titulo='A cota de antes (dados de antes do Teste 5):')
    for b in BS:
        prev[str(b)]['p0_antes'] = cota[b]['trav']
        prev[str(b)]['p0_sem_antes'] = cota[b]['sem']
    for b in PONTOS_B:
        r5 = colchete(b, D0, SEIS[:-1], codigo=520 + BS.index(b))
        prev[str(b)]['cz5'], prev[str(b)]['sup5'], prev[str(b)]['estat5'] = r5['cz'], r5['sup'], r5.get('estat')
    guardar(prev)


def guardar(prev):
    os.makedirs(VERIF, exist_ok=True)
    if os.path.exists(ARQ_PREV):
        velho = json.load(open(ARQ_PREV, encoding='utf-8'))
        dif = [b for b in prev if any(not np.isclose(prev[b][k] or 0, velho['valores'][b].get(k) or 0, atol=1e-9)
                                     for k in ('prev', 'cz6', 'sup6'))]
        out(f"\n[previsões] já guardadas em {velho['gravado_em']}; "
            + ('as de agora saem IGUAIS' if not dif else f'DIFERENTES em b = {dif}: mande esta saída'))
        return velho
    doc = dict(gravado_em=time.strftime('%Y-%m-%d %H:%M:%S'), valores=prev)
    json.dump(doc, open(ARQ_PREV, 'w', encoding='utf-8'), indent=1)
    out(f'\n[previsões] guardadas em {ARQ_PREV} ({doc["gravado_em"]})')
    return doc


# ==============================================================================
# A GRADE DA PARTE D (regra do pré-registro)
# ==============================================================================
def fixar_grade_d(D, cota):
    """De cruzamento(801, 1601) - 0,01 até p0(1601), nos p da grade de 1601 (se 1601 não tiver p0, até o
    maior p da grade de 1601); no mínimo 5 pontos, completando para baixo."""
    if os.path.exists(ARQ_GRADE_D):
        g = json.load(open(ARQ_GRADE_D, encoding='utf-8'))
        out(f"\n[grade da Parte D] já fixada em {g['gravado_em']}: "
            + '; '.join(f"b = {b}: {', '.join(f'{p:.4f}' for p in ps)}" for b, ps in g['grade'].items()))
        return g
    grade = {}
    for i, b in enumerate(BS):
        r = colchete(b, D, SEIS, codigo=540 + i)
        ps = sorted(D[b][1601])
        p0 = cota[b]['por_L'].get(1601, ps[-1])
        if r['cz'] is None:
            out(f'[grade da Parte D] b = {b}: sem cruzamento (801, 1601); b fica fora da Parte D')
            continue
        g = [p for p in ps if r['cz'] - 0.01 - 1e-9 <= p <= p0 + 1e-9]
        abaixo = [p for p in ps if p < (g[0] if g else p0)]
        while len(g) < 5 and abaixo:
            g.insert(0, abaixo.pop())
        grade[str(b)] = g
    doc = dict(gravado_em=time.strftime('%Y-%m-%d %H:%M:%S'), grade=grade)
    json.dump(doc, open(ARQ_GRADE_D, 'w', encoding='utf-8'), indent=1)
    out(f'\n[grade da Parte D] fixada agora ({doc["gravado_em"]}) em {ARQ_GRADE_D}: '
        + '; '.join(f"b = {b}: {', '.join(f'{p:.4f}' for p in ps)}" for b, ps in grade.items()))
    return doc


# ==============================================================================
# AS PARTES
# ==============================================================================
def parte_a(cota_antes, cota):
    out('\n' + '=' * 100)
    out('PARTE A — a cota com a cauda de L = 1601')
    out('=' * 100)
    for b in BS:
        a, d = cota_antes[b]['trav'], cota[b]['trav']
        out(f"  b = {b}: p0 (indecisas = travadas) {f4(a)} -> {f4(d)} (L = {cota[b]['L_trav']}); sem teto "
            f"{f4(cota_antes[b]['sem'])} -> {f4(cota[b]['sem'])}")


def parte_b(D, D0, prev):
    out('\n' + '=' * 100)
    out('PARTE B — a grade fina dentro das casas invertidas (regra 5B)')
    out('=' * 100)
    res = {}
    for i, b in enumerate(PONTOS_B):
        if not all(completo(D[b], L, PONTOS_B[b]) for L in (401, 801, 1601)):
            out(f'  b = {b}: Parte B incompleta')
            continue
        out(f'  b = {b}')
        pv = prev['valores'][str(b)]
        out(f"    antes (Teste 4): cinco tamanhos {f4(pv['cz5'])} contra {f4(pv['sup5'])}; seis {f4(pv['cz6'])} "
            f"contra {f4(pv['sup6'])}")
        r5 = colchete(b, D, SEIS[:-1], codigo=560 + i)
        r6 = colchete(b, D, SEIS, codigo=570 + i)
        linha_colchete('cinco tamanhos, grade fina', r5)
        inv6 = linha_colchete('seis tamanhos, grade fina', r6)
        v = regra_inversao(inv6, r6.get('estat', np.nan))
        out(f'    REGRA 5B (seis tamanhos): inversão {v}')
        res[b] = dict(r5=r5, r6=r6, veredito=v)
    return res


def parte_c(D, C):
    out('\n' + '=' * 100)
    out('PARTE C — o destino das indecisas de b = 1,633 em L = 1601 (teto 48 000; regra 5C)')
    out('=' * 100)
    b = 1.633
    troca = {}
    total = sum(len(v) for v in C.values())
    if total == 0:
        out('  sem dados da Parte C')
        return None, None
    out(f"  {'p':>6} | {'n':>4} | {'alcançam até 24 000':>19} | {'até 48 000':>10} | {'travam':>6} | {'seguem indecisas':>16}")
    for (bb, L, p), regs in sorted(C.items()):
        if bb != b or L != 1601:
            continue
        a24 = sum(1 for r in regs.values() if r['marcos'].get('24000', [r['alc']])[0] == 1)
        n = len(regs)
        a = sum(1 for r in regs.values() if r['alc'] == 1)
        tr = sum(1 for r in regs.values() if r['alc'] == 0)
        ind = sum(1 for r in regs.values() if r['alc'] == 2)
        out(f'  {p:6.3f} | {n:4d} | {a24:19d} | {a:10d} | {tr:6d} | {ind:16d}')
        troca[p] = {s: r['alc'] for s, r in regs.items()}
    # a variante de teto longo: só a grade do Teste 4 em 1601, com os desfechos de 48 000 nas indecisas
    Dl = {bb: collections.defaultdict(dict) for bb in D}
    for bb in D:
        for L in D[bb]:
            for p, e in D[bb][L].items():
                if bb == b and L == 1601 and e['fonte'] != 'Teste 4':
                    continue
                if bb == b and L == 1601 and p in troca:
                    e2 = dict(e)
                    e2['alc'] = e['alc'].copy()
                    e2['frac'] = e['frac'].copy()
                    for s, r in C[(b, 1601, p)].items():
                        e2['alc'][s], e2['frac'][s] = r['alc'], r['frac']
                    e2['teto'], e2['marcos'] = 48000, {}
                    Dl[bb][L][p] = e2
                elif bb == b and L == 1601:
                    e2 = dict(e)
                    e2['teto'], e2['marcos'] = 48000, {}
                    Dl[bb][L][p] = e2
                else:
                    Dl[bb][L][p] = e
    completos = all(len(C[(b, 1601, p)]) == int((D[b][1601][p]['alc'] == 2).sum()) for p in troca)
    r = colchete(b, Dl, SEIS, tetos={1601: 48000}, codigo=590)
    inv = linha_colchete('seis tamanhos, teto 48 000 em 1601', r)
    v = regra_inversao(inv, r.get('estat', np.nan))
    out(f'    REGRA 5C: com o teto de 48 000 em L = 1601, inversão {v}'
        + ('' if completos else '  [PARTE C INCOMPLETA: provisório]'))
    return {b: {1601: troca}}, v


def parte_d(D, prev, cota):
    out('\n' + '=' * 100)
    out('PARTE D — o sétimo tamanho, L = 3201 (regras 5D)')
    out('=' * 100)
    res = {}
    for i, b in enumerate(BS):
        if 3201 not in D[b] or not D[b][3201]:
            continue
        ps = sorted(D[b][3201])
        idx = ATD.validas(D[b][3201], ps, 24000)
        out(f'  b = {b}: {len(idx)} sementes completas nos {len(ps)} pontos de 3201')
        if len(idx) < MIN_SEMENTES_D:
            out(f'    menos de {MIN_SEMENTES_D}: sem decisão (Parte D incompleta)')
            continue
        pv = prev['valores'][str(b)]
        med, banda_med, n = ATD.medida(b, D, 3201, 24000, 600 + i)
        z = ATD.z_de(med, banda_med, pv['prev'], pv['banda'])
        out(f"    5D-1 p_1/2(3201): previsto {f4(pv['prev'])} (68%: {f4(pv['banda'][0])} a {f4(pv['banda'][1])}); "
            f"medido {f4(med)} (68%: {f4(banda_med[0])} a {f4(banda_med[1])}); z = {z:+.1f} -> "
            + ('previsão CONFIRMADA' if np.isfinite(z) and abs(z) <= Z_MAX else 'previsão NÃO CONFIRMADA'))
        r7 = colchete(b, D, SETE, codigo=610 + i)
        inv = linha_colchete('5D-2 sete tamanhos', r7)
        lo, hi = pv['pc6'] - pv['barra6'], pv['pc6'] + pv['barra6']
        dentro = np.isfinite(r7['pc']) and lo <= r7['pc'] <= hi
        out(f"    5D-3 p*_c de sete tamanhos {f4(r7['pc'])} ± {f4(r7.get('barra', np.nan))}: "
            + ('MANTIDO (dentro do intervalo de seis tamanhos)' if dentro else 'REVISTO (fora do intervalo de seis tamanhos)'))
        out(f"    5D-4 intervalo sem ajuste: de {f4(r7['cz'])} (cruzamento 1601-3201) a {f4(cota[b]['trav'])} "
            f"(p0, L = {cota[b]['L_trav']}); antes, de {f4(pv['cz6'])} a {f4(pv['p0_antes'])}")
        res[b] = dict(r7=r7, med=med, z=z, inv=inv)
    return res


def resumo_final(D, cota, rd):
    out('\n' + '=' * 100)
    out('RESUMO PARA A OPÇÃO B: intervalo sem ajuste [cruzamento do maior par, p0] e estimativa de ponto')
    out('=' * 100)
    out(f"  {'b':>6} | {'intervalo sem ajuste':>22} | {'p0 sem teto':>11} | {'estimativa de ponto':>24} | {'tamanhos':>8}")
    for i, b in enumerate(BS):
        r = rd[b]['r7'] if b in rd else colchete(b, D, SEIS, codigo=630 + i)
        tam = 'sete' if b in rd else 'seis'
        out(f"  {b:6.3f} | {f4(r['cz']):>9} a {f4(cota[b]['trav']):>9} | {f4(cota[b]['sem']):>11} | "
            f"{f4(r['pc']):>9} ± {f4(r.get('barra', np.nan)):>9} | {tam:>8}")
    pares = [('8/5', 1.55, 1.633), ('3/2', 1.45, 1.55), ('4/3', 1.29, 1.367), ('7/5', 1.367, 1.45),
             ('5/4', 1.07, 1.29)]
    out('\n  Os intervalos sem ajuste separam os degraus? (separa se o p0 do b maior fica abaixo do cruzamento do'
        ' b menor, ou vice-versa)')
    for nome, b1, b2 in pares:
        r1 = rd[b1]['r7'] if b1 in rd else colchete(b1, D, SEIS, codigo=650 + BS.index(b1))
        r2 = rd[b2]['r7'] if b2 in rd else colchete(b2, D, SEIS, codigo=650 + BS.index(b2))
        sep = (cota[b1]['trav'] is not None and r2['cz'] is not None and cota[b1]['trav'] < r2['cz']) or \
              (cota[b2]['trav'] is not None and r1['cz'] is not None and cota[b2]['trav'] < r1['cz'])
        out(f"    {nome}: b = {b1} [{f4(r1['cz'])}, {f4(cota[b1]['trav'])}] e b = {b2} [{f4(r2['cz'])}, "
            f"{f4(cota[b2]['trav'])}] -> " + ('SEPARADOS' if sep else 'sobrepostos'))


def main():
    os.makedirs(VERIF, exist_ok=True)
    if '--previsoes' in sys.argv:
        previsoes()
        open(os.path.join(VERIF, 'previsoes_teste5.txt'), 'w', encoding='utf-8').write(buf.getvalue())
        return
    if not os.path.exists(ARQ_PREV):
        sys.exit('[ERRO] rode antes: python analise_teste5.py --previsoes')
    prev = json.load(open(ARQ_PREV, encoding='utf-8'))
    out(f"ANÁLISE DO TESTE 5 (previsões guardadas em {prev['gravado_em']})")
    D, C = carregar(com_t5=True)
    D0, _ = carregar(com_t5=False)
    n5 = sum(sementes(e) for b in D for L in D[b] for e in D[b][L].values() if e['fonte'] == 'Teste 5')
    out(f'realizações do Teste 5 lidas: {n5} nas Partes A, B e D; {sum(len(v) for v in C.values())} na Parte C')
    cota_antes = {b: dict(trav=prev['valores'][str(b)]['p0_antes'], sem=prev['valores'][str(b)]['p0_sem_antes'])
                  for b in BS}
    troca, _ = parte_c(D, C)
    out()
    cota = tabela_cota(D, troca, titulo='A cota com todos os dados (sem teto: com os desfechos da Parte C):')
    parte_a(cota_antes, cota)
    parte_b(D, D0, prev)
    a_b_completas = all(completo(D[b], 1601, PONTOS_A[b]) for b in BS) and \
        all(completo(D[b], L, PONTOS_B[b]) for b in PONTOS_B for L in (401, 801, 1601))
    if a_b_completas:
        fixar_grade_d(D, cota)
    else:
        out('\n[grade da Parte D] as Partes A e B ainda não estão completas; a grade será fixada quando estiverem')
    rd = parte_d(D, prev, cota)
    resumo_final(D, cota, rd)
    open(os.path.join(VERIF, 'teste5.txt'), 'w', encoding='utf-8').write(buf.getvalue())
    print(f"\n[gravado] {os.path.join(VERIF, 'teste5.txt')}")


if __name__ == '__main__':
    main()
