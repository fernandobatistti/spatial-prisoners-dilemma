"""
analise_testes_degraus.py — análise do Teste 4 (os degraus depois de 4/3 e de 3/2 com L = 801 e 1601).
Não simula nada. As regras de decisão estão em PREREGISTRO_teste4.md (08/12/2026), escritas antes de
existir qualquer dado novo; este script só as aplica.

    python analise_testes_degraus.py --previsoes   # antes da rodada: reprodução da Tabela 5.1 e as
                                                   # previsões para L = 801 (~2 min)
    python analise_testes_degraus.py               # depois: tudo o que houver (Parte A; B, se houver)

Lê:
  limiar_dinamico_v3_moore1_eps1e-05_n09/resultados_b*.json e analise_resumo.json   (Tabela 5.1)
  testes_degraus_moore1_eps1e-05_n09/resultados.jsonl         (testes_degraus.py)
  testes_estresse_moore1_eps1e-05_n09/resultados.jsonl        (Teste 2: só para conferir as 2400
                                                               realizações repetidas em L = 801)
Usa os estimadores da Tabela 5.1 (meia_altura, cruzamento, extrapolar e banda de
fig_5_01_03_limiar_dinamico.py) e os critérios do teste sem ajuste (teste_sem_ajuste.py), sem mudar
nenhum deles. Tetos proporcionais a L, como nas Tabelas 5.1 e 5.7: 3000 passos até L = 401, 6000 em
L = 801, 12 000 em L = 1601; indecisos contados como não alcance. Bootstrap: 1000 reamostragens das
sementes, mesmo conjunto de índices em todos os p de um tamanho, tamanhos independentes; gerador com
semente fixa por (b, grandeza), de modo que cada número independe da ordem em que é calculado.

Grava resultados_verificacao/testes_degraus.txt (com --previsoes: previsoes_teste4.txt) e guarda as
previsões, com data e hora, em resultados_verificacao/previsoes_teste4.json: as de L = 801 na primeira
vez que o script roda; as de L = 1601 na primeira vez que roda com a Parte A completa. Nas vezes
seguintes, confere que saem iguais às guardadas.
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
import fig_5_01_03_limiar_dinamico as F   # noqa: E402  (só os estimadores; não desenha nada)
import teste_sem_ajuste as TSA            # noqa: E402  (só os critérios; o main dele não roda)

PASTA_A = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')
ARQ_T4 = os.path.join(AQUI, 'testes_degraus_moore1_eps1e-05_n09', 'resultados.jsonl')
ARQ_T2 = os.path.join(AQUI, 'testes_estresse_moore1_eps1e-05_n09', 'resultados.jsonl')
VERIF = os.path.join(AQUI, 'resultados_verificacao')
ARQ_PREV = os.path.join(VERIF, 'previsoes_teste4.json')
ARQ_GRADE_B = os.path.join(VERIF, 'grade_1601_teste4.json')
N = 400
N_BOOT = 1000
BS = (1.367, 1.45, 1.55, 1.633)
CONTROLE = 1.70          # acima de 5/3: na Tabela 5.1, nenhuma invasão em p = 0; 0,1 e 0,2
TA = (51, 101, 201, 401)
TETO_L = {51: 3000, 101: 3000, 201: 3000, 401: 3000, 801: 6000, 1601: 12000}
Z_MAX = 2.0

# Fixado no pré-registro: Tabela 5.1 da dissertação (quatro tamanhos), valores arredondados como lá
TABELA_5_1 = {1.367: dict(inf=0.195, sup=0.211, pc=0.203, barra=0.010, psi=1.37),
              1.45: dict(inf=0.200, sup=0.215, pc=0.208, barra=0.011, psi=1.52),
              1.55: dict(inf=0.127, sup=0.135, pc=0.131, barra=0.006, psi=1.08),
              1.633: dict(inf=0.136, sup=0.145, pc=0.140, barra=0.006, psi=1.13)}
# b = 1,29 com seis tamanhos (Tabela 5.8 da dissertação; testes_estresse.txt), para o degrau em 4/3
B129_SEIS = dict(pc=0.3521, barra=0.0011)
DEGRAUS = [('4/3', 1.29, 1.367), ('3/2', 1.45, 1.55)]       # regra 4G
INTERNOS = [('7/5', 1.367, 1.45), ('8/5', 1.55, 1.633)]     # só descritivo

buf = io.StringIO()


def out(s=''):
    print(s, flush=True)
    buf.write(s + '\n')


def fmt(v, casas=4):
    return 'n/d' if v is None or not np.isfinite(v) else f'{v:.{casas}f}'


def gerador(b, codigo):
    return np.random.default_rng([2026, 12, 8, int(round(b * 1000)), codigo])


# ==============================================================================
# LEITURA: D[b][L][p] = dict(alc, frac, t, teto, marcos={m: (alc_m, frac_m)}, fonte), arrays de 400
# alinhados pela semente s (alc = -1 e frac = NaN onde a semente ainda não rodou)
# ==============================================================================
def carregar():
    D = {b: collections.defaultdict(dict) for b in BS}
    for b in BS:
        arq = os.path.join(PASTA_A, f'resultados_b{b:.4f}.json')
        if not os.path.exists(arq):
            sys.exit(f'[ERRO] não achei {arq}')
        d = json.load(open(arq, encoding='utf-8'))
        for k, e in d.items():
            if k.startswith('_'):
                continue
            D[b][e['L']][round(e['p'], 4)] = dict(alc=np.array(e['alc']), frac=np.array(e['frac'], float),
                                                  t=np.array(e['t']), teto=3000, marcos={}, fonte='Tabela 5.1')
    grupos = collections.defaultdict(list)
    if os.path.exists(ARQ_T4):
        for linha in open(ARQ_T4, encoding='utf-8'):
            if linha.strip():
                r = json.loads(linha)
                grupos[(r['b'], r['L'], round(r['p'], 4))].append(r)
    for (b, L, p), regs in grupos.items():
        D.setdefault(b, collections.defaultdict(dict))
        if p in D[b][L]:
            sys.exit(f'[ERRO] ponto repetido entre a Tabela 5.1 e o Teste 4: b = {b}, L = {L}, p = {p}')
        teto = regs[0]['teto']
        ms = sorted(int(m) for m in regs[0]['marcos'])
        e = dict(alc=np.full(N, -1), frac=np.full(N, np.nan), t=np.full(N, -1), teto=teto,
                 marcos={m: (np.full(N, -1), np.full(N, np.nan)) for m in ms}, fonte='Teste 4',
                 seg=np.full(N, np.nan))
        for r in regs:
            s = r['s']
            e['alc'][s], e['frac'][s], e['t'][s], e['seg'][s] = r['alc'], r['frac'], r['t'], r['seg']
            for m in ms:
                c, f = r['marcos'][str(m)]
                e['marcos'][m][0][s], e['marcos'][m][1][s] = c, f
        D[b][L][p] = e
    resumo = json.load(open(os.path.join(PASTA_A, 'analise_resumo.json'), encoding='utf-8'))
    return D, resumo


def estado(e, m):
    """(alc, frac) da realização com teto m. Só existe para m <= teto da rodada."""
    if m == e['teto']:
        return e['alc'], e['frac']
    if m < e['teto'] and m in e['marcos']:
        return e['marcos'][m]
    raise KeyError(f'teto {m} indisponível (rodada com teto {e["teto"]}, marcos {sorted(e["marcos"])})')


def validas(DL, ps, m):
    ok = np.ones(N, bool)
    for p in ps:
        ok &= estado(DL[p], m)[0] >= 0
    return np.where(ok)[0]


def alvo(a, ia):
    return (a == 1) | ((a == 2) & ia)


def pmeia(DL, ps, idx, m, ia=False):
    return F.meia_altura(ps, [alvo(estado(DL[p], m)[0][idx], ia).mean() for p in ps])


def terr(DL, ps, idx, m):
    return [np.nanmean(estado(DL[p], m)[1][idx]) for p in ps]


def grade(Db, L):
    """Até L = 401, a grade de passo 0,02 da Tabela 5.1; em 801 e 1601, a do Teste 4."""
    if L <= 401:
        return sorted(p for p, e in Db[L].items() if e['fonte'] == 'Tabela 5.1')
    return sorted(Db[L])


def completo(Db, L, ps, m):
    return len(validas(Db[L], ps, m)) == N


# ==============================================================================
# O COLCHETE COM UM CONJUNTO DE TAMANHOS
# ==============================================================================
def colchete(b, D, Ls, tetos=None, ia=False, boot=True, prever=None, codigo=0):
    """Estimativas inferior (cruzamento do território entre os dois maiores L, na grade comum) e
    superior (extrapolação das meias alturas), p*_c e barra como na Tabela 5.1. Com prever = L', dá
    também a previsão de p_1/2(L') pelo ajuste e a sua banda (mesmas reamostragens)."""
    tetos = {**TETO_L, **(tetos or {})}
    Db = D[b]
    gr = {L: grade(Db, L) for L in Ls}
    idx = {L: validas(Db[L], gr[L], tetos[L]) for L in Ls}
    y = [pmeia(Db[L], gr[L], idx[L], tetos[L], ia) for L in Ls]
    La, Lb = Ls[-2], Ls[-1]
    com = [p for p in sorted(Db[Lb]) if p in Db[La]] if Lb > 401 else [p for p in gr[Lb] if p in gr[La]]
    ia_, ib_ = validas(Db[La], com, tetos[La]), validas(Db[Lb], com, tetos[Lb])
    cz = F.cruzamento(com, terr(Db[La], com, ia_, tetos[La]), terr(Db[Lb], com, ib_, tetos[Lb]))
    pc_, a_, x_ = F.extrapolar(Ls, y) if all(v is not None for v in y) else (np.nan, np.nan, np.nan)
    r = dict(Ls=tuple(Ls), y=y, cz=cz, sup=pc_, a=a_, x=x_, com=com, n={L: len(idx[L]) for L in Ls},
             nc=(len(ia_), len(ib_)), tetos={L: tetos[L] for L in Ls})
    r['pc'] = 0.5 * (cz + pc_) if cz is not None and np.isfinite(pc_) else np.nan
    r['sist'] = 0.5 * abs(pc_ - cz) if cz is not None and np.isfinite(pc_) else np.nan
    if prever and np.isfinite(pc_):
        r['prev'] = pc_ + a_ * float(prever) ** (-x_)
    if not boot:
        return r
    rng = gerador(b, codigo)
    czb = [F.cruzamento(com, terr(Db[La], com, rng.choice(ia_, len(ia_)), tetos[La]),
                        terr(Db[Lb], com, rng.choice(ib_, len(ib_)), tetos[Lb])) for _ in range(N_BOOT)]
    supb, xb, prevb = [], [], []
    for _ in range(N_BOOT):
        yk = [pmeia(Db[L], gr[L], rng.choice(idx[L], len(idx[L])), tetos[L], ia) for L in Ls]
        if all(v is not None for v in yk):
            pk, ak, xk = F.extrapolar(Ls, yk)
            if np.isfinite(pk):
                supb.append(pk)
                xb.append(xk)
                if prever:
                    prevb.append(pk + ak * float(prever) ** (-xk))
    r.update(cz_banda=F.banda(czb), sup_banda=F.banda(supb), x_banda=F.banda(xb))
    if prever:
        r['prev_banda'] = F.banda(prevb)
    est = [0.5 * (hi - lo) for lo, hi in (r['cz_banda'], r['sup_banda']) if np.isfinite(lo) and np.isfinite(hi)]
    r['estat'] = float(max(est)) if est else np.nan
    r['barra'] = r['sist'] + r['estat'] if np.isfinite(r['sist']) else np.nan
    return r


def medida(b, D, L, m, codigo):
    """p_1/2(L) com teto m na grade do Teste 4, e a banda de 68% pelas sementes de L."""
    Db = D[b]
    ps = grade(Db, L)
    idx = validas(Db[L], ps, m)
    med = pmeia(Db[L], ps, idx, m)
    rng = gerador(b, codigo)
    mb = [pmeia(Db[L], ps, rng.choice(idx, len(idx)), m) for _ in range(N_BOOT)]
    return med, F.banda(mb), len(idx)


def z_de(med, banda_med, prev, banda_prev):
    if med is None or not np.isfinite(prev):
        return np.nan
    s = np.hypot(0.5 * (banda_prev[1] - banda_prev[0]), 0.5 * (banda_med[1] - banda_med[0]))
    return (med - prev) / s if s > 0 else np.nan


def veredito_valor(cz, sup, pc, lo, hi):
    if cz is None or not np.isfinite(sup):
        return 'n/d'
    if cz > hi:
        return 'REFUTADO (para cima): o cruzamento sozinho passa do limite superior do intervalo publicado'
    if sup < lo:
        return 'REFUTADO (para baixo): a extrapolação sozinha fica abaixo do limite inferior do intervalo publicado'
    if cz > sup:
        return 'A REVISAR: o colchete se inverteu, e o valor publicado depende dele'
    if lo <= pc <= hi:
        return 'MANTIDO: colchete válido e ponto médio dentro do intervalo publicado'
    return 'A REVISAR: o ponto médio cai fora do intervalo publicado'


# ==============================================================================
# PREVISÕES GUARDADAS
# ==============================================================================
def guardar_previsoes(parte, valores, havia_dados):
    os.makedirs(VERIF, exist_ok=True)
    reg = json.load(open(ARQ_PREV, encoding='utf-8')) if os.path.exists(ARQ_PREV) else {}
    if parte not in reg:
        reg[parte] = dict(gravado_em=time.strftime('%d/%m/%Y %H:%M:%S'), havia_dados_do_tamanho_previsto=havia_dados,
                          valores={f'{b:g}': v for b, v in valores.items()})
        json.dump(reg, open(ARQ_PREV, 'w', encoding='utf-8'), indent=1)
        return f'guardadas agora ({reg[parte]["gravado_em"]})' + (
            '; ATENÇÃO: já havia dados do tamanho previsto' if havia_dados else
            ', antes de existir qualquer dado do tamanho previsto')
    g = reg[parte]
    iguais = all(np.allclose(g['valores'].get(f'{b:g}', [np.nan] * 3), v, rtol=0, atol=1e-12, equal_nan=True)
                 for b, v in valores.items())
    quando = 'antes de existir dado do tamanho previsto' if not g['havia_dados_do_tamanho_previsto'] else \
        'quando JÁ havia dados do tamanho previsto'
    return (f'IGUAIS às guardadas em {g["gravado_em"]} ({quando})' if iguais else
            f'DIFERENTES das guardadas em {g["gravado_em"]}: algo mudou nos dados antigos ou no script; mande esta saída')


def grade_b(cz, meia, grade801):
    """Regra do pré-registro: de 0,01 abaixo do cruzamento (401, 801) a 0,01 acima de p_1/2(801), em
    múltiplos de 0,01 (para baixo e para cima), no mínimo 5 pontos (completando alternadamente acima e
    abaixo), dentro da grade de L = 801."""
    if cz is None or meia is None:
        return None
    lo = int(np.floor(round(cz * 100, 6))) - 1
    hi = int(np.ceil(round(meia * 100, 6))) + 1
    acima = True
    while hi - lo + 1 < 5:
        if acima:
            hi += 1
        else:
            lo -= 1
        acima = not acima
    g = [round(k / 100, 2) for k in range(lo, hi + 1)]
    return g if all(any(abs(p - q) < 1e-9 for q in grade801) for p in g) else None


def fixar_grade_b(D, RA, havia):
    grades = {}
    for b in BS:
        r5 = RA[b]['r5']
        g = grade_b(r5['cz'], r5['y'][-1], sorted(D[b][801]))
        if g is None:
            return (f'[ATENÇÃO] não foi possível fixar a grade de L = 1601 para b = {b} (cruzamento (401, 801) = '
                    f'{fmt(r5["cz"])}, p_1/2(801) = {fmt(r5["y"][-1])}, grade de 801 {sorted(D[b][801])}): '
                    'NÃO rode a Parte B; mande esta saída')
        grades[f'{b:g}'] = g
    if os.path.exists(ARQ_GRADE_B):
        g0 = json.load(open(ARQ_GRADE_B, encoding='utf-8'))
        return (f"grade de L = 1601: IGUAL à fixada em {g0['gravado_em']}" if g0['grade'] == grades else
                f"grade de L = 1601: DIFERENTE da fixada em {g0['gravado_em']} ({g0['grade']}); mande esta saída")
    if havia:
        return '[ATENÇÃO] já há dados de L = 1601 sem grade fixada; mande esta saída'
    os.makedirs(VERIF, exist_ok=True)
    reg = dict(gravado_em=time.strftime('%d/%m/%Y %H:%M:%S'), grade=grades)
    json.dump(reg, open(ARQ_GRADE_B, 'w', encoding='utf-8'), indent=1)
    return (f"grade de L = 1601 fixada agora ({reg['gravado_em']}), pela regra do pré-registro: "
            + '; '.join(f'b = {b}: {g[0]:.2f} a {g[-1]:.2f} ({len(g)} pontos)' for b, g in grades.items())
            + '. Pode rodar: python testes_degraus.py --parte B')


# ==============================================================================
# 0. REPRODUÇÃO DA TABELA 5.1 E PREVISÕES PARA L = 801
# ==============================================================================
def reproducao(D, resumo):
    out('\n' + '=' * 100)
    out('0. REPRODUÇÃO DA TABELA 5.1 (quatro tamanhos, L = 51 a 401, teto 3000) E PREVISÕES PARA L = 801')
    out('=' * 100)
    out(f"   {'b':>6} | {'inferior':>8} {'superior':>8} {'psi':>5} | {'p*_c ± barra (analise_resumo.json)':>34} | "
        f"{'Tabela 5.1':>25} | confere")
    tudo = True
    prevs = {}
    for b in BS:
        r4 = colchete(b, D, TA, prever=801, codigo=1)
        q = resumo[f'{b:g}']
        barra = q['sist'] + q['estat']
        t = TABELA_5_1[b]
        ok = (abs(r4['cz'] - q['inferior']['p']) < 1e-9 and abs(r4['sup'] - q['superior']['p']) < 1e-9
              and abs(r4['x'] - q['expoente']) < 1e-9 and round(q['inferior']['p'], 3) == t['inf']
              and round(q['superior']['p'], 3) == t['sup'] and round(q['pc'], 3) == t['pc']
              and round(barra, 3) == t['barra'] and round(q['expoente'], 2) == t['psi'])
        tudo &= ok
        out(f"   {b:6.3f} | {r4['cz']:8.4f} {r4['sup']:8.4f} {r4['x']:5.2f} | {q['pc']:>20.4f} ± {barra:.4f} | "
            f"{t['pc']:.3f} ± {t['barra']:.3f} (psi {t['psi']:.2f}) | {'IGUAL' if ok else 'DIFERENTE'}")
        prevs[b] = (r4['prev'], *r4['prev_banda'])
    out('   ' + ('-> os dados lidos são os da Tabela 5.1' if tudo else
                 '-> DIFERENTE: os dados lidos não são os da Tabela 5.1; NÃO rode o Teste 4; mande esta saída'))
    out('\n   Previsões (regra 4A): p_1/2(801) pelo ajuste p_1/2(L) = p*_c + a L^(-psi) com L = 51 a 401;')
    out('   banda de 68% pelas reamostragens das sementes de L = 51 a 401 (nenhum dado de L = 801 entra)')
    for b in BS:
        out(f'     b = {b:5.3f}: previsto p_1/2(801) = {prevs[b][0]:.4f}  (68%: {prevs[b][1]:.4f} a {prevs[b][2]:.4f})')
    havia = any(801 in D[b] and D[b][801] for b in BS)
    out('   previsões ' + guardar_previsoes('A_L801', {b: list(v) for b, v in prevs.items()}, havia))
    return tudo, prevs


# ==============================================================================
# PARTE A: CINCO TAMANHOS
# ==============================================================================
def parte_a(b, D, prev801, q4):
    out('\n' + '=' * 100)
    out(f'PARTE A, b = {b}: cinco tamanhos (L = 51 a 801)')
    out('=' * 100)
    Db = D[b]
    if 801 not in Db or not Db[801]:
        out('  ainda não há dados de L = 801')
        return None
    p801 = grade(Db, 801)
    falta401 = [p for p in p801 if p not in Db[401]]
    n801 = len(validas(Db[801], p801, 6000))
    com = [p for p in p801 if p in Db[401]]
    n401 = len(validas(Db[401], com, 3000))
    out(f'grade de L = 801: {p801}')
    out(f'sementes completas: L = 801 {n801}, L = 401 na grade de 801 {n401} (de {N})'
        + (f'; faltam em L = 401 os p {falta401}' if falta401 else ''))
    incompleto = n801 < N or n401 < N or bool(falta401)
    if incompleto:
        out('  [aviso] rodada incompleta: os números abaixo são provisórios e as regras NÃO valem ainda')

    # P_alc e horizonte em L = 801
    out('\n   L = 801: P_alc com teto 3000 / 6000 / 12 000 / 20 000 (indecisos como não alcance), indecisas e território')
    out(f"   {'p':>5} | {'P_alc 3000':>10} {'6000':>6} {'12000':>6} {'20000':>6} | {'Wilson 68% (6000)':>17} | "
        f"{'indecisas 6000, 20000':>21} | {'alcances após 3000, 6000':>24} | {'território (6000)':>17}")
    idx = validas(Db[801], p801, 6000)
    tarde3 = tarde6 = 0
    for p in p801:
        e = Db[801][p]
        Ps = [alvo(estado(e, m)[0][idx], False).mean() for m in (3000, 6000, 12000, 20000)]
        a6 = estado(e, 6000)[0][idx]
        k = int((a6 == 1).sum())
        lo, hi = TSA.wilson(k, len(idx))
        a20, t20 = e['alc'][idx], e['t'][idx]
        u6, u20 = int((a6 == 2).sum()), int((a20 == 2).sum())
        d3 = int(((a20 == 1) & (t20 > 3000)).sum())
        d6 = int(((a20 == 1) & (t20 > 6000)).sum())
        tarde3 += d3
        tarde6 += d6
        out(f"   {p:5.2f} | {Ps[0]:10.3f} {Ps[1]:6.3f} {Ps[2]:6.3f} {Ps[3]:6.3f} |    [{lo:5.3f}, {hi:5.3f}] | "
            f"{u6:9d}, {u20:<9d} | {d3:12d}, {d6:<9d} | {np.nanmean(estado(e, 6000)[1][idx]):17.4f}")
    out(f'   alcances depois de t = 3000, somados nos p: {tarde3}; depois de t = 6000: {tarde6}')

    # 4A
    med, mb, _ = medida(b, D, 801, 6000, codigo=2)
    prev, plo, phi = prev801
    z = z_de(med, mb, prev, (plo, phi))
    out('\n4A. Teste fora da amostra: p_1/2(801), teto 6000, previsto pelo ajuste de quatro tamanhos (Tabela 5.1)')
    out(f'   previsto = {fmt(prev)}  (68%: {fmt(plo)} a {fmt(phi)})')
    out(f'   medido   = {fmt(med)}  (68%: {fmt(mb[0])} a {fmt(mb[1])})')
    if np.isfinite(z):
        out(f'   medido - previsto = {med - prev:+.4f} = {z:+.1f} vezes a meia largura combinada')
    v4a = 'n/d' if not np.isfinite(z) else ('CONFIRMADA' if abs(z) <= Z_MAX else 'NÃO CONFIRMADA')
    out(f'   REGRA 4A (|z| <= 2): previsão {v4a}')

    # 4B e 4C
    r5 = colchete(b, D, TA + (801,), prever=1601, codigo=3)
    out('\n4B. O colchete com cinco tamanhos (teto 6000 em L = 801)')
    out(f"   p comuns a 401 e 801: {r5['com']}")
    out(f"   inferior: cruzamento (401, 801) = {fmt(r5['cz'])}  (68%: {fmt(r5['cz_banda'][0])} a {fmt(r5['cz_banda'][1])});"
        f"  o (201, 401) da Tabela 5.1 era {q4['inferior']['p']:.4f}")
    out('   p_1/2(L): ' + ', '.join(f'{L}: {fmt(v)}' for L, v in zip(r5['Ls'], r5['y'])))
    out(f"   superior: extrapolação com L = 51 a 801 = {fmt(r5['sup'])}  (68%: {fmt(r5['sup_banda'][0])} a "
        f"{fmt(r5['sup_banda'][1])}), psi = {r5['x']:.3f} (68%: {r5['x_banda'][0]:.2f} a {r5['x_banda'][1]:.2f}), "
        f"a = {r5['a']:.3f};  a de quatro tamanhos era {q4['superior']['p']:.4f}")
    v4b = 'n/d'
    if np.isfinite(r5['pc']):
        out(f"   p*_c (cinco tamanhos) = {r5['pc']:.4f} ± {r5['barra']:.4f}  (sistemática {r5['sist']:.4f}, "
            f"estatística {r5['estat']:.4f})")
        v4b = 'MANTIDO (inferior abaixo da superior)' if r5['cz'] <= r5['sup'] else 'INVERTIDO (inferior acima da superior)'
    out(f'   REGRA 4B (cruzamento (401, 801) <= extrapolação de cinco tamanhos): colchete {v4b}')
    mono = []
    if r5['cz'] is not None:
        mono.append(f"cruzamento sobe com L: {'sim' if r5['cz'] >= q4['inferior']['p'] else 'NÃO'} "
                    f"({q4['inferior']['p']:.4f} -> {fmt(r5['cz'])})")
    if r5['y'][-1] is not None and r5['y'][-2] is not None:
        mono.append(f"meia altura desce com L: {'sim' if r5['y'][-1] <= r5['y'][-2] else 'NÃO'} "
                    f"({fmt(r5['y'][-2])} -> {fmt(r5['y'][-1])})")
    out('   monotonicidade: ' + '; '.join(mono))
    t = TABELA_5_1[b]
    lo4, hi4 = t['pc'] - t['barra'], t['pc'] + t['barra']
    v4c = veredito_valor(r5['cz'], r5['sup'], r5['pc'], lo4, hi4)
    out(f"\n4C. O valor publicado com quatro tamanhos: {t['pc']:.3f} ± {t['barra']:.3f} = [{lo4:.3f}, {hi4:.3f}]")
    out(f'   REGRA 4C (cinco tamanhos): valor da Tabela 5.1 {v4c}')

    # 4D: horizonte em L = 801
    out('\n4D. Horizonte de tempo: o mesmo colchete de cinco tamanhos com outros tetos em L = 801 (L <= 401: 3000)')
    out(f"   {'teto em 801':>11} | {'p_1/2(801)':>10} | {'cruzamento':>10} | {'extrapolação':>12} | {'p*_c':>7} | psi")
    hz = {}
    for m in (3000, 6000, 12000, 20000):
        rm = colchete(b, D, TA + (801,), tetos={801: m}, boot=False)
        hz[m] = rm
        out(f"   {m:11d} | {fmt(rm['y'][-1]):>10} | {fmt(rm['cz']):>10} | {fmt(rm['sup']):>12} | {fmt(rm['pc']):>7} | "
            f"{rm['x']:.3f}")
    d = abs(hz[20000]['pc'] - hz[6000]['pc'])
    v4d = 'n/d' if not (np.isfinite(d) and np.isfinite(r5['barra'])) else (
        'NÃO PESA na precisão da barra' if d <= r5['barra'] else 'PESA: a diferença passa da barra')
    out(f"   |p*_c(teto 20 000) - p*_c(teto 6000)| = {fmt(d)};  barra de cinco tamanhos = {fmt(r5['barra'])}")
    out(f'   REGRA 4D: o horizonte de tempo {v4d}')

    # descritivo: indecisos como alcance
    ra = colchete(b, D, TA + (801,), ia=True, boot=False)
    out('\n   Convenção alternativa (indecisos como alcance, em todos os tamanhos; só os valores centrais):')
    out("   p_1/2(L): " + ', '.join(f'{L}: {fmt(v)}' for L, v in zip(ra['Ls'], ra['y']))
        + f";  extrapolação {fmt(ra['sup'])};  p*_c {fmt(ra['pc'])}")
    if incompleto:
        v4a, v4b, v4c, v4d = (v + ' (PROVISÓRIO: rodada incompleta)' for v in (v4a, v4b, v4c, v4d))
    return dict(r5=r5, v4a=v4a, v4b=v4b, v4c=v4c, v4d=v4d, completo=not incompleto)


# ==============================================================================
# PARTE B: SEIS TAMANHOS
# ==============================================================================
def parte_b(b, D, ra):
    out('\n' + '=' * 100)
    out(f'PARTE B, b = {b}: seis tamanhos (L = 51 a 1601)')
    out('=' * 100)
    Db = D[b]
    if 1601 not in Db or not Db[1601]:
        out('  ainda não há dados de L = 1601')
        return None
    p16 = grade(Db, 1601)
    falta801 = [p for p in p16 if p not in Db[801]]
    n16 = len(validas(Db[1601], p16, 12000))
    out(f'grade de L = 1601: {p16}; sementes completas: {n16} (de {N})')
    incompleto = n16 < N or bool(falta801) or not ra['completo']
    if incompleto:
        out('  [aviso] rodada incompleta (ou Parte A incompleta): números provisórios; as regras NÃO valem ainda')
    out("\n   L = 1601: P_alc com teto 3000 / 6000 / 12 000, indecisas e território")
    out(f"   {'p':>5} | {'P_alc 3000':>10} {'6000':>6} {'12000':>6} | {'indecisas 6000, 12000':>21} | "
        f"{'alcances após 6000':>18} | {'território (12000)':>18}")
    idx = validas(Db[1601], p16, 12000)
    tarde = 0
    for p in p16:
        e = Db[1601][p]
        Ps = [alvo(estado(e, m)[0][idx], False).mean() for m in (3000, 6000, 12000)]
        a6, a12, t12 = estado(e, 6000)[0][idx], e['alc'][idx], e['t'][idx]
        d6 = int(((a12 == 1) & (t12 > 6000)).sum())
        tarde += d6
        out(f"   {p:5.2f} | {Ps[0]:10.3f} {Ps[1]:6.3f} {Ps[2]:6.3f} | {int((a6 == 2).sum()):9d}, {int((a12 == 2).sum()):<9d} | "
            f"{d6:18d} | {np.nanmean(e['frac'][idx]):18.4f}")
    out(f'   alcances depois de t = 6000, somados nos p: {tarde}')

    r5 = ra['r5']
    med, mb, _ = medida(b, D, 1601, 12000, codigo=4)
    z = z_de(med, mb, r5.get('prev', np.nan), r5.get('prev_banda', (np.nan, np.nan)))
    out('\n4E. Teste fora da amostra: p_1/2(1601), teto 12 000, previsto pelo ajuste de cinco tamanhos (51 a 801)')
    out(f"   previsto = {fmt(r5.get('prev', np.nan))}  (68%: {fmt(r5['prev_banda'][0])} a {fmt(r5['prev_banda'][1])})")
    out(f'   medido   = {fmt(med)}  (68%: {fmt(mb[0])} a {fmt(mb[1])})')
    if np.isfinite(z):
        out(f"   medido - previsto = {med - r5['prev']:+.4f} = {z:+.1f} vezes a meia largura combinada")
    v4e = 'n/d' if not np.isfinite(z) else ('CONFIRMADA' if abs(z) <= Z_MAX else 'NÃO CONFIRMADA')
    out(f'   REGRA 4E (|z| <= 2): previsão {v4e}')

    r6 = colchete(b, D, TA + (801, 1601), codigo=5)
    out('\n4F. O colchete com seis tamanhos (teto 6000 em 801, 12 000 em 1601)')
    out(f"   p comuns a 801 e 1601: {r6['com']}")
    out(f"   inferior: cruzamento (801, 1601) = {fmt(r6['cz'])}  (68%: {fmt(r6['cz_banda'][0])} a {fmt(r6['cz_banda'][1])});"
        f"  o (401, 801) era {fmt(r5['cz'])}")
    out('   p_1/2(L): ' + ', '.join(f'{L}: {fmt(v)}' for L, v in zip(r6['Ls'], r6['y'])))
    out(f"   superior: extrapolação com L = 51 a 1601 = {fmt(r6['sup'])}  (68%: {fmt(r6['sup_banda'][0])} a "
        f"{fmt(r6['sup_banda'][1])}), psi = {r6['x']:.3f}, a = {r6['a']:.3f};  a de cinco tamanhos era {fmt(r5['sup'])}")
    v4f = 'n/d'
    if np.isfinite(r6['pc']):
        out(f"   p*_c (seis tamanhos) = {r6['pc']:.4f} ± {r6['barra']:.4f}  (sistemática {r6['sist']:.4f}, "
            f"estatística {r6['estat']:.4f})")
        v4f = 'MANTIDO (inferior abaixo da superior)' if r6['cz'] <= r6['sup'] else 'INVERTIDO (inferior acima da superior)'
    out(f'   REGRA 4F (cruzamento (801, 1601) <= extrapolação de seis tamanhos): colchete {v4f}')
    mono = []
    if r6['cz'] is not None and r5['cz'] is not None:
        mono.append(f"cruzamento sobe com L: {'sim' if r6['cz'] >= r5['cz'] else 'NÃO'} ({fmt(r5['cz'])} -> {fmt(r6['cz'])})")
    if med is not None and r6['y'][-2] is not None:
        mono.append(f"meia altura desce com L: {'sim' if med <= r6['y'][-2] else 'NÃO'} ({fmt(r6['y'][-2])} -> {fmt(med)})")
    out('   monotonicidade: ' + '; '.join(mono))
    t = TABELA_5_1[b]
    lo4, hi4 = t['pc'] - t['barra'], t['pc'] + t['barra']
    v4c6 = veredito_valor(r6['cz'], r6['sup'], r6['pc'], lo4, hi4)
    out(f"   REGRA 4C com seis tamanhos (substitui a de cinco no que vai para o artigo): valor da Tabela 5.1 {v4c6}")
    hz = {m: colchete(b, D, TA + (801, 1601), tetos={1601: m}, boot=False)['pc'] for m in (6000, 12000)}
    out(f"   horizonte em 1601 (descritivo): p*_c de seis tamanhos com teto 6000 em 1601 = {fmt(hz[6000])}; "
        f"com 12 000 = {fmt(hz[12000])}")
    rai = colchete(b, D, TA + (801, 1601), ia=True, boot=False)
    out(f"   indecisos como alcance (só valores centrais): extrapolação {fmt(rai['sup'])}; p*_c {fmt(rai['pc'])}")
    if incompleto:
        v4e, v4f, v4c6 = (v + ' (PROVISÓRIO: rodada incompleta)' for v in (v4e, v4f, v4c6))
    return dict(r6=r6, v4e=v4e, v4f=v4f, v4c6=v4c6, completo=not incompleto)


# ==============================================================================
# TESTE SEM AJUSTE COM OS PARES DE TAMANHOS NOVOS (descritivo)
# ==============================================================================
def sem_ajuste(b, D, La, Lb, pc_final):
    Db = D[b]
    if Lb not in Db or not Db[Lb]:
        return
    ps = [p for p in sorted(Db[Lb]) if p in Db[La]]
    ma, mb = TETO_L[La], TETO_L[Lb]
    ia_, ib_ = validas(Db[La], ps, ma), validas(Db[Lb], ps, mb)
    if len(ia_) < N or len(ib_) < N:
        out(f'   ({La}, {Lb}): dados incompletos; nada a fazer')
        return
    for ia in (False, True):
        conv = 'indecisos como alcance' if ia else 'indecisos como ancoramento (convenção da Tabela 5.1)'
        cl = {n: [] for n in TSA.CRITERIOS}
        linhas = []
        for p in ps:
            a1 = alvo(estado(Db[La][p], ma)[0], ia).astype(float)
            a2 = alvo(estado(Db[Lb][p], mb)[0], ia).astype(float)
            sg = TSA._sigma(a1, a2)
            marcas = []
            for n, crit in TSA.CRITERIOS.items():
                s = (a1.sum() > 0) and bool(crit(a1, a2))
                cl[n].append((p, 'S' if s else 'D'))
                marcas.append('satura' if s else 'decai')
            z = (a1.mean() - a2.mean()) / sg if sg > 0 else float('nan')
            linhas.append(f'     {p:5.2f} | {a1.mean():7.4f} {a2.mean():7.4f} | {z:+7.2f} | ' + ' '.join(f'{m:>10}' for m in marcas))
        out(f'   ({La}, {Lb}) | {conv}')
        out(f"     {'p':>5} | {'P(' + str(La) + ')':>7} {'P(' + str(Lb) + ')':>7} | {'queda/σ':>7} | "
            + ' '.join(f'{n:>10}' for n in TSA.CRITERIOS))
        for linha in linhas:
            out(linha)
        for n in TSA.CRITERIOS:
            us = pd_ = None
            for p, c in cl[n]:
                if pd_ is None and c == 'S':
                    us = p
                elif pd_ is None and c == 'D' and us is not None:
                    pd_ = p
            nm = pd_ is not None and any(c == 'S' and p > pd_ for p, c in cl[n])
            if us is not None and pd_ is not None:
                dentro = (np.isfinite(pc_final) and us <= pc_final <= pd_)
                iv = f'{us:.2f} a {pd_:.2f}' + ('' if not np.isfinite(pc_final) else
                                                  ('  (contém p*_c final)' if dentro else '  (NÃO contém p*_c final)'))
            else:
                iv = 'sem intervalo'
            out(f'     {n:>12}: limiar entre {iv}' + ('   [não monotônico]' if nm else ''))


# ==============================================================================
# CONFERÊNCIA CONTRA O TESTE 2 E TEMPO GASTO
# ==============================================================================
def conferir_teste2(D):
    if not os.path.exists(ARQ_T2):
        out('\nconferência com o Teste 2: arquivo do Teste 2 não encontrado; pulando')
        return
    tot = ig = 0
    for linha in open(ARQ_T2, encoding='utf-8'):
        if not linha.strip():
            continue
        x = json.loads(linha)
        if x.get('parte') != 2:
            continue
        e = D.get(x['b'], {}).get(x['L'], {}).get(round(x['p'], 4))
        if e is None or e['alc'][x['s']] < 0:
            continue
        tot += 1
        ig += (int(e['alc'][x['s']]), float(e['frac'][x['s']]), int(e['t'][x['s']])) == (x['alc'], x['frac'], x['t'])
    out(f'\nconferência com o Teste 2 (mesmas realizações em L = 801, teto 20 000): {ig} de {tot} iguais'
        + ('' if ig == tot else '  <- HÁ DIFERENÇAS: mande esta saída'))


def controle(D):
    out('\n' + '=' * 100)
    out(f'4H. CONTROLE ACIMA DE 5/3: b = {CONTROLE}, L = 801, teto 20 000')
    out('=' * 100)
    Dc = D.get(CONTROLE, {}).get(801, {})
    if not Dc:
        out('  ainda não há dados')
        return 'n/d'
    tot = alc = ind = 0
    for p in sorted(Dc):
        a = Dc[p]['alc'][Dc[p]['alc'] >= 0]
        tot += len(a)
        alc += int((a == 1).sum())
        ind += int((a == 2).sum())
        out(f'   p = {p:.2f}: {len(a)} realizações; alcançam {int((a == 1).sum())}; indecisas {int((a == 2).sum())}')
    completo = tot == N * len(Dc)
    v = ('CONFIRMADO: nenhuma realização invade' if alc == 0 else
         f'REFUTADO: {alc} realizações invadem acima de 5/3') + ('' if completo else ' (PROVISÓRIO: rodada incompleta)')
    out(f'   REGRA 4H: "acima de 5/3 não há invasão" {v}' + (f'; {ind} seguem indecisas' if ind else ''))
    return v


def tempo_gasto(D):
    for L in (401, 801, 1601):
        segs = [e['seg'][e['alc'] >= 0] for b in D for p, e in D[b].get(L, {}).items() if e['fonte'] == 'Teste 4']
        if segs:
            s = np.concatenate(segs)
            out(f'   L = {L:4d}: {len(s)} realizações, {s.sum() / 3600:.1f} h de processador '
                f'(média {s.mean():.1f} s; máxima {s.max():.0f} s)')


# ==============================================================================
def main():
    so_previsoes = '--previsoes' in sys.argv
    D, resumo = carregar()
    out('TESTE 4: OS DEGRAUS DEPOIS DE 4/3 E DE 3/2 COM L = 801 E 1601 (pré-registro de 08/12/2026: '
        'PREREGISTRO_teste4.md)')
    out(f'dados novos: {ARQ_T4}' + ('' if os.path.exists(ARQ_T4) else ' (ainda não existe)'))
    ok, prevs = reproducao(D, resumo)
    if so_previsoes or not ok:
        salvar('previsoes_teste4.txt')
        return
    conferir_teste2(D)
    RA, RB = {}, {}
    for b in BS:
        RA[b] = parte_a(b, D, prevs[b], resumo[f'{b:g}'])
    completos_a = all(RA[b] and RA[b]['completo'] for b in BS)
    if completos_a:
        havia = any(1601 in D[b] and D[b][1601] for b in BS)
        msg = guardar_previsoes('B_L1601', {b: [RA[b]['r5'].get('prev', np.nan), *RA[b]['r5']['prev_banda']]
                                            for b in BS}, havia)
        out('\nPrevisões para a Parte B (regra 4E): p_1/2(1601) pelo ajuste de cinco tamanhos (51 a 801), teto 6000 em 801')
        for b in BS:
            r5 = RA[b]['r5']
            out(f"     b = {b:5.3f}: previsto p_1/2(1601) = {fmt(r5.get('prev', np.nan))}  "
                f"(68%: {fmt(r5['prev_banda'][0])} a {fmt(r5['prev_banda'][1])})")
        out('   previsões ' + msg)
        out('   ' + fixar_grade_b(D, RA, havia))
    for b in BS:
        if RA[b]:
            RB[b] = parte_b(b, D, RA[b])

    out('\n' + '=' * 100)
    out('TESTE SEM AJUSTE COM OS PARES DE TAMANHOS NOVOS (descritivo; critérios de teste_sem_ajuste.py)')
    out('=' * 100)
    final = {}
    for b in BS:
        if RB.get(b) and np.isfinite(RB[b]['r6']['pc']):
            final[b] = (RB[b]['r6']['pc'], RB[b]['r6']['barra'], 'seis tamanhos')
        elif RA.get(b) and np.isfinite(RA[b]['r5']['pc']):
            final[b] = (RA[b]['r5']['pc'], RA[b]['r5']['barra'], 'cinco tamanhos')
        out(f'\n b = {b}')
        sem_ajuste(b, D, 401, 801, final.get(b, (np.nan,))[0])
        sem_ajuste(b, D, 801, 1601, final.get(b, (np.nan,))[0])

    out('\n' + '=' * 100)
    out('4G. OS DEGRAUS (hipótese H2) COM AS ESTIMATIVAS FINAIS')
    out('=' * 100)
    final[1.29] = (B129_SEIS['pc'], B129_SEIS['barra'], 'seis tamanhos, Tabela 5.8')
    v4g = {}
    for nome, b1, b2 in DEGRAUS + INTERNOS:
        if b1 in final and b2 in final:
            d = final[b1][0] - final[b2][0]
            s = final[b1][1] + final[b2][1]
            res = 'resolvido' if abs(d) > s else 'NÃO resolvido'
            if (nome, b1, b2) in DEGRAUS:
                v4g[nome] = f'degrau em {nome} {res}' + ('' if d > 0 else ' (SENTIDO OPOSTO)')
            out(f'   {nome}: p*_c({b1}) - p*_c({b2}) = {final[b1][0]:.4f} - {final[b2][0]:.4f} = {d:+.4f}; soma das barras '
                f'{s:.4f} -> {res}' + ('   [regra 4G]' if (nome, b1, b2) in DEGRAUS else '   [descritivo]')
                + f'   ({final[b1][2]}; {final[b2][2]})')

    v4h = controle(D)
    out('\n' + '=' * 100)
    out('TEMPO DE PROCESSADOR GASTO')
    tempo_gasto(D)
    out('\n' + '=' * 100)
    out('RESUMO DOS VEREDITOS')
    for b in BS:
        if RA.get(b):
            out(f"  b = {b}: 4A {RA[b]['v4a']}; 4B {RA[b]['v4b']}; 4C (cinco) {RA[b]['v4c']}; 4D {RA[b]['v4d']}")
        if RB.get(b):
            out(f"           4E {RB[b]['v4e']}; 4F {RB[b]['v4f']}; 4C (seis) {RB[b]['v4c6']}")
        if b in final:
            out(f"           p*_c final ({final[b][2]}) = {final[b][0]:.4f} ± {final[b][1]:.4f}")
    provisorio = any(R.get(b) and not R[b]['completo'] for R in (RA, RB) for b in BS)
    for nome, v in v4g.items():
        out(f'  4G: {v}' + (' (PROVISÓRIO: rodada incompleta)' if provisorio else ''))
    out(f'  4H: {v4h}')
    salvar('testes_degraus.txt')


def salvar(nome):
    os.makedirs(VERIF, exist_ok=True)
    arq = os.path.join(VERIF, nome)
    open(arq, 'w', encoding='utf-8').write(buf.getvalue())
    print(f'\n(gravado em {arq})')


if __name__ == '__main__':
    main()
