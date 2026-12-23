"""
analise_testes_estresse.py — análise dos testes de estresse do artigo 1. Não simula nada.

    python analise_testes_estresse.py

As previsões e as regras de decisão estão fixadas em PREREGISTRO_testes.md (08/12/2026), antes de
existir qualquer dado de L = 1601 ou do Teste 2; este script só as aplica.

Lê:
  limiar_dinamico_v3_moore1_eps1e-05_n09/resultados_b*.json   (L = 51 a 401, grade de passo 0,02)
  testes_banca_moore1_eps1e-05/F_grade_fina.jsonl             (como em analise_L801.py)
  limiar_dinamico_L801_moore1_eps1e-05_n09/resultados_L801.jsonl   (L = 801, Fase 1)
  testes_estresse_moore1_eps1e-05_n09/resultados.jsonl        (testes_estresse.py)
Usa os estimadores da Tabela 5.1 (fig_5_01_03_limiar_dinamico.py), a leitura de analise_L801.py e o
teste de McNemar de tab_5_03_pareado_limiares.py, sem mudar nenhum deles.

Imprime e grava em resultados_verificacao/testes_estresse.txt:
  0. reprodução: as estimativas de cinco tamanhos de analise_L801.txt (devem sair iguais);
  Teste 1 (b = 1,07 e 1,29): P_alc em L = 801 e 1601; 1A, previsão de p_1/2(1601) pelo ajuste de
     cinco tamanhos contra o valor medido; 1B, cruzamento do território entre 801 e 1601 e
     extrapolação com seis tamanhos (o colchete); 1C, o p*_c de seis tamanhos contra o intervalo
     publicado com cinco; e o veredito de cada regra;
  Teste 2: McNemar exato em 7/5 (b = 1,367 -> 1,45), L = 801, na célula fixada (p = 0,22), com o
     pior caso dos indecisos e o teto de 3000 para comparação; células vizinhas sem inferência.
"""
import collections
import io
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import analise_L801 as A                  # noqa: E402  (leitura e funções; não roda a análise dele)
import tab_5_03_pareado_limiares as TP    # noqa: E402  (mcnemar, contagens, pior_caso)

F = A.F
ARQ_NOVO = os.path.join(AQUI, 'testes_estresse_moore1_eps1e-05_n09', 'resultados.jsonl')
SAIDA = os.path.join(AQUI, 'resultados_verificacao', 'testes_estresse.txt')
N_BOOT = 1000
rng = np.random.default_rng(2026)
buf = io.StringIO()

# Fixado no pré-registro (de analise_L801.txt; Tabela 5.7 da dissertação; Tabela VI do artigo)
PUBLICADO = {
    1.07: dict(pc5=0.3582, barra5=0.0038, sup5=0.3610, a5=4.837, x5=1.120, inf5=0.3553, meia801=0.3634),
    1.29: dict(pc5=0.3501, barra5=0.0018, sup5=0.3506, a5=2.845, x5=0.955, inf5=0.3496, meia801=0.3557),
}
CELULA_7_5 = 0.22          # célula do Teste 2 fixada de antemão (a de L = 401 na Tabela IX do artigo)
ALFA = 0.05


def out(s=''):
    print(s)
    buf.write(s + '\n')


def fmt(v, casas=4):
    return 'n/d' if v is None or not np.isfinite(v) else f'{v:.{casas}f}'


def carregar_novos(D):
    if not os.path.exists(ARQ_NOVO):
        sys.exit(f'[ERRO] não achei {ARQ_NOVO}: rode antes python testes_estresse.py')
    novos = collections.defaultdict(list)
    for l in open(ARQ_NOVO, encoding='utf-8'):
        if l.strip():
            r = json.loads(l)
            novos[(r['parte'], r['b'], r['L'], round(r['p'], 4))].append(r)
    P2 = {}
    for (parte, b, L, p), regs in novos.items():
        e = dict(A.de_registros(regs), fonte='estresse')
        if parte == 1:
            D.setdefault(b, collections.defaultdict(dict))
            D[b][L][p] = e
        else:
            P2[(b, L, p)] = e
    return P2


def meia_boot(dados_L, ps, idx):
    return [A.p_meia(dados_L, ps, rng.choice(idx, len(idx)), 10 ** 9) for _ in range(N_BOOT)]


# ==============================================================================
# TESTE 1
# ==============================================================================
def teste1(b, D):
    pub = PUBLICADO[b]
    out('\n' + '=' * 100)
    out(f'TESTE 1, b = {b}')
    out('=' * 100)
    if 1601 not in D[b] or not D[b][1601]:
        out('  ainda não há dados de L = 1601')
        return
    TA = (51, 101, 201, 401)
    grossa = {L: sorted(p for p, e in D[b][L].items() if e['fonte'] == 'grossa') for L in TA}
    idxA = {L: A.sementes_validas(D[b][L], grossa[L]) for L in TA}
    f1 = sorted(p for p, e in D[b][801].items() if e['fonte'] == 'Fase 1')
    todos801 = sorted(D[b][801])
    p1601 = sorted(D[b][1601])
    i801 = A.sementes_validas(D[b][801], f1)
    i801t = A.sementes_validas(D[b][801], todos801)
    i1601 = A.sementes_validas(D[b][1601], p1601)
    out(f'sementes completas: L = 801 (grade da Fase 1) {len(i801)}, L = 801 (com os p novos) {len(i801t)}, '
        f'L = 1601 {len(i1601)} (de 400)')
    incompleto = len(i1601) < 400 or len(i801t) < 400
    if incompleto:
        out('  [aviso] rodada incompleta: os números abaixo são provisórios e as regras NÃO valem ainda')

    # 0. reprodução
    y5 = [A.p_meia(D[b][L], grossa[L], idxA[L], 10 ** 9) for L in TA] + [A.p_meia(D[b][801], f1, i801, 10 ** 9)]
    Ls5 = list(TA) + [801]
    pc5, a5, x5 = F.extrapolar(Ls5, y5)
    p401 = sorted(D[b][401])
    com45 = [p for p in f1 if p in D[b][401]]
    i401c = A.sementes_validas(D[b][401], com45)

    def terr(L, ps, idx):
        return [np.nanmean(D[b][L][p]['frac'][idx]) for p in ps]
    cz5 = F.cruzamento(com45, terr(401, com45, i401c), terr(801, com45, i801))
    ok0 = (abs(pc5 - pub['sup5']) < 5e-5 and abs(cz5 - pub['inf5']) < 5e-5 and abs(y5[-1] - pub['meia801']) < 5e-5)
    out(f"\n0. Reprodução (analise_L801.txt): p_1/2(801) = {fmt(y5[-1])} (publicado {pub['meia801']}); "
        f"cruzamento (401, 801) = {fmt(cz5)} ({pub['inf5']}); extrapolação de cinco tamanhos = {fmt(pc5)} "
        f"({pub['sup5']}), a = {a5:.3f} ({pub['a5']}), x = {x5:.3f} ({pub['x5']}) -> "
        + ('IGUAL' if ok0 else 'DIFERENTE: os dados lidos não são os da análise publicada; mande esta saída'))

    # P_alc
    out('\n   P_alc (alcance) e território final médio, nos p de L = 1601')
    out(f"   {'L':>5} {'p':>6} | {'n':>4} {'P_alc':>6} {'intervalo 68%':>15} | {'território':>10} | {'indec.':>6} | "
        f"{'decididas depois de t = 3000, 6000':>34} | {'t máx. (alc.)':>12}")
    for L, idx in ((801, i801t), (1601, i1601)):
        for p in p1601:
            if p not in D[b][L]:
                continue
            e = D[b][L][p]
            a, t = e['alc'][idx], e['t'][idx]
            k = int((a == 1).sum())
            lo, hi = A.wilson(k, len(idx))
            tm = int(t[a == 1].max()) if (a == 1).any() else 0
            out(f"   {L:5d} {p:6.3f} | {len(idx):4d} {k / max(len(idx), 1):6.3f} [{lo:5.3f}, {hi:5.3f}] | "
                f"{np.nanmean(e['frac'][idx]):10.4f} | {int((a == 2).sum()):6d} | "
                f"{int(((a != 2) & (t > 3000)).sum()):27d}, {int(((a != 2) & (t > 6000)).sum()):5d} | {tm:12d}")

    # 1A. previsão fora da amostra
    prev = pc5 + a5 * 1601.0 ** (-x5)
    prevs = []
    for _ in range(N_BOOT):
        yk = [A.p_meia(D[b][L], grossa[L], rng.choice(idxA[L], len(idxA[L])), 10 ** 9) for L in TA]
        yk.append(A.p_meia(D[b][801], f1, rng.choice(i801, len(i801)), 10 ** 9))
        if all(v is not None for v in yk):
            pk, ak, xk = F.extrapolar(Ls5, yk)
            if np.isfinite(pk):
                prevs.append(pk + ak * 1601.0 ** (-xk))
    plo, phi = F.banda(prevs)
    med = A.p_meia(D[b][1601], p1601, i1601, 10 ** 9)
    mlo, mhi = F.banda(meia_boot(D[b][1601], p1601, i1601))
    out('\n1A. Teste fora da amostra: p_1/2(1601) previsto pelo ajuste de cinco tamanhos (51 a 801)')
    out(f'   previsto = {fmt(prev)}  (68%: {fmt(plo)} a {fmt(phi)})   [pré-registro: {pub["sup5"] + pub["a5"] * 1601 ** -pub["x5"]:.4f}]')
    z = np.nan
    if med is None:
        out(f'   medido   = n/d: P_alc de L = 1601 não cruza 1/2 na grade {p1601}; mande esta saída')
    else:
        out(f'   medido   = {fmt(med)}  (68%: {fmt(mlo)} a {fmt(mhi)})')
        s = np.hypot(0.5 * (phi - plo), 0.5 * (mhi - mlo))
        z = (med - prev) / s
        out(f'   medido - previsto = {med - prev:+.4f} = {z:+.1f} vezes a meia largura combinada')
    v1a = 'CONFIRMADA' if np.isfinite(z) and abs(z) <= 2 else 'NÃO CONFIRMADA'
    out(f'   REGRA 1A (|medido - previsto| <= 2 meias larguras combinadas): previsão {v1a}')

    # 1B. colchete com seis tamanhos
    comuns = [p for p in p1601 if p in D[b][801]]
    i801c = A.sementes_validas(D[b][801], comuns)
    i16c = A.sementes_validas(D[b][1601], comuns)
    cz6 = F.cruzamento(comuns, terr(801, comuns, i801c), terr(1601, comuns, i16c))
    czb = [F.cruzamento(comuns, terr(801, comuns, rng.choice(i801c, len(i801c))),
                        terr(1601, comuns, rng.choice(i16c, len(i16c)))) for _ in range(N_BOOT)]
    clo, chi = F.banda(czb)
    Ls6 = Ls5 + [1601]
    y6 = y5 + [med]
    pc6, a6, x6 = F.extrapolar(Ls6, y6) if med is not None else (np.nan, np.nan, np.nan)
    sup6 = []
    for _ in range(N_BOOT):
        yk = [A.p_meia(D[b][L], grossa[L], rng.choice(idxA[L], len(idxA[L])), 10 ** 9) for L in TA]
        yk.append(A.p_meia(D[b][801], f1, rng.choice(i801, len(i801)), 10 ** 9))
        yk.append(A.p_meia(D[b][1601], p1601, rng.choice(i1601, len(i1601)), 10 ** 9))
        if all(v is not None for v in yk):
            pk, _, _ = F.extrapolar(Ls6, yk)
            if np.isfinite(pk):
                sup6.append(pk)
    slo, shi = F.banda(sup6)
    out('\n1B. O colchete com o sexto tamanho')
    out(f'   p comuns a 801 e 1601: {comuns}')
    out(f'   estimativa inferior: cruzamento (801, 1601) = {fmt(cz6)}  (68%: {fmt(clo)} a {fmt(chi)});  '
        f'o (401, 801) era {fmt(cz5)}')
    out('   p_1/2(L): ' + ', '.join(f'{L}: {fmt(v)}' for L, v in zip(Ls6, y6)))
    out(f'   estimativa superior: extrapolação com L = 51 a 1601 = {fmt(pc6)}  (68%: {fmt(slo)} a {fmt(shi)}), '
        f'x = {x6:.3f}, a = {a6:.3f};  a de cinco tamanhos era {fmt(pc5)}')
    p801t = A.p_meia(D[b][801], todos801, i801t, 10 ** 9)
    if p801t is not None and med is not None:
        pc6t, _, x6t = F.extrapolar(Ls6, y5[:-1] + [p801t, med])
        out(f'   sensibilidade: com p_1/2(801) na grade fina de 801 ({fmt(p801t)}), a extrapolação dá {fmt(pc6t)} (x = {x6t:.3f})')
    v1b = 'n/d'
    pc6c = barra6 = np.nan
    if cz6 is not None and np.isfinite(pc6):
        pc6c = 0.5 * (cz6 + pc6)
        sist = 0.5 * abs(pc6 - cz6)
        est = max(0.5 * (chi - clo), 0.5 * (shi - slo))
        barra6 = sist + est
        out(f'   p*_c (seis tamanhos) = {pc6c:.4f} ± {barra6:.4f}  (sistemática {sist:.4f}, estatística {est:.4f})')
        v1b = 'MANTIDO (inferior abaixo da superior)' if cz6 <= pc6 else 'INVERTIDO (inferior acima da superior)'
    out(f'   REGRA 1B (cruzamento (801, 1601) <= extrapolação de seis tamanhos): colchete {v1b}')
    mono = []
    if cz6 is not None and cz5 is not None:
        mono.append(f'cruzamento sobe com L: {"sim" if cz6 >= cz5 else "NÃO"} ({fmt(cz5)} -> {fmt(cz6)})')
    if med is not None:
        mono.append(f'meia altura desce com L: {"sim" if med <= y5[-1] else "NÃO"} ({fmt(y5[-1])} -> {fmt(med)})')
    out('   monotonicidade: ' + '; '.join(mono))

    # 1C. o número do artigo
    lo5, hi5 = pub['pc5'] - pub['barra5'], pub['pc5'] + pub['barra5']
    out(f"\n1C. O valor publicado com cinco tamanhos: {pub['pc5']:.4f} ± {pub['barra5']:.4f} = [{lo5:.4f}, {hi5:.4f}]")
    if not np.isfinite(pc6c):
        v1c = 'n/d'
    elif cz6 > hi5:
        v1c = 'REFUTADO: a estimativa inferior sozinha já passa do intervalo publicado'
    elif cz6 > pc6:
        v1c = 'A REVISAR: o colchete se inverteu (regra 1B), e o valor publicado depende dele'
    elif lo5 <= pc6c <= hi5:
        v1c = 'MANTIDO: colchete válido e valor central de seis tamanhos dentro do intervalo publicado'
    else:
        v1c = 'A REVISAR: o valor central de seis tamanhos cai fora do intervalo publicado'
    out(f'   REGRA 1C: valor do artigo {v1c}')
    if incompleto:
        v1a, v1b, v1c = (v + ' (PROVISÓRIO: rodada incompleta)' for v in (v1a, v1b, v1c))
    return dict(v1a=v1a, v1b=v1b, v1c=v1c)


# ==============================================================================
# TESTE 2
# ==============================================================================
def teste2(P2, D):
    out('\n' + '=' * 100)
    out('TESTE 2: o deslocamento em 7/5 (b = 1,367 -> 1,45), L = 801, mesmas 400 sementes dos dois lados')
    out('=' * 100)
    ps = sorted({p for (b, L, p) in P2 if L == 801})
    if not ps:
        out('  ainda não há dados do Teste 2')
        return
    out('desfecho: alcançou = 1; travou e indeciso (teto 20000) contam como não alcançou, como na Tabela IX')
    out(f"  {'p':>5} {'teto':>6} | {'n':>4} {'antes':>5} {'depois':>6} | {'passam a invadir':>16} {'deixam de':>9} | "
        f"{'McNemar':>8} | {'pior caso dos indecisos':>24} | {'indecisos (antes, depois)':>25}")
    veredito = 'n/d'
    for p in ps:
        e1, e2 = P2.get((1.367, 801, p)), P2.get((1.45, 801, p))
        if e1 is None or e2 is None:
            continue
        ok = (e1['alc'] >= 0) & (e2['alc'] >= 0)
        for teto in (20000, 3000):
            a1, a2 = e1['alc'][ok].copy(), e2['alc'][ok].copy()
            if teto == 3000:
                a1[(a1 != 2) & (e1['t'][ok] > 3000)] = 2
                a2[(a2 != 2) & (e2['t'][ok] > 3000)] = 2
            r1, r2 = a1 == 1, a2 == 1
            g, l = int((~r1 & r2).sum()), int((r1 & ~r2).sum())
            c = TP.contagens(a1, a2)
            gw, lw = TP.pior_caso(c, g, l)
            pv, pw = TP.mcnemar(g, l), TP.mcnemar(gw, lw)
            marca = '  <- célula fixada' if abs(p - CELULA_7_5) < 1e-9 and teto == 20000 else ''
            out(f"  {p:5.2f} {teto:6d} | {int(ok.sum()):4d} {int(r1.sum()):5d} {int(r2.sum()):6d} | {g:16d} {l:9d} | "
                f"{TP.fmt_p(pv):>8} | {gw:5d} x {lw:<5d} p = {TP.fmt_p(pw):>8} | "
                f"{int((a1 == 2).sum()):11d}, {int((a2 == 2).sum()):<11d}{marca}")
            if abs(p - CELULA_7_5) < 1e-9 and teto == 20000:
                if int(ok.sum()) < 400:
                    veredito = 'PROVISÓRIO (rodada incompleta)'
                elif g > l and pv < ALFA and pw < ALFA:
                    veredito = 'CONFIRMADO (mesmo sentido de L = 401, p < 0,05 também no pior caso)'
                elif l > g and pv < ALFA:
                    veredito = 'SENTIDO OPOSTO ao de L = 401 (p < 0,05): o deslocamento em 7/5 não se sustenta'
                else:
                    veredito = 'NÃO CONFIRMADO (p >= 0,05 ou não resiste ao pior caso dos indecisos)'
    # referência: a célula de L = 401 do experimento do limiar (Tabela IX)
    if 1.367 in D and 1.45 in D and 401 in D[1.367] and CELULA_7_5 in D[1.367][401]:
        a1, a2 = D[1.367][401][CELULA_7_5]['alc'], D[1.45][401][CELULA_7_5]['alc']
        r1, r2 = a1 == 1, a2 == 1
        g, l = int((~r1 & r2).sum()), int((r1 & ~r2).sum())
        out(f'  referência, L = 401, p = {CELULA_7_5} (teto 3000): antes {int(r1.sum())}, depois {int(r2.sum())}, '
            f'{g} x {l}, p = {TP.fmt_p(TP.mcnemar(g, l))}  (Tabela IX: 147, 185, 101 x 63, 0,004)')
    out(f'  REGRA 2 (célula p = {CELULA_7_5}, teto 20000, alfa = 0,05, um único teste): deslocamento em 7/5 {veredito}')
    return veredito


def main():
    D, conf = A.carregar(A.ARQ_801)
    for b in (1.367, 1.45):        # para a referência de L = 401 do Teste 2
        arq = os.path.join(A.PASTA_A, f'resultados_b{b:.4f}.json')
        if os.path.exists(arq):
            d = json.load(open(arq, encoding='utf-8'))
            D[b] = collections.defaultdict(dict)
            for k, e in d.items():
                if not k.startswith('_'):
                    D[b][e['L']][round(e['p'], 4)] = dict(alc=np.array(e['alc']), frac=np.array(e['frac']),
                                                          t=np.array(e['t']), fonte='grossa')
    P2 = carregar_novos(D)
    out('TESTES DE ESTRESSE DO ARTIGO 1 (pré-registro de 08/12/2026: PREREGISTRO_testes.md)')
    out(f'dados novos: {ARQ_NOVO}')
    vs = {b: teste1(b, D) for b in (1.07, 1.29)}
    v2 = teste2(P2, D)
    out('\n' + '=' * 100)
    out('RESUMO DOS VEREDITOS')
    for b, v in vs.items():
        if v:
            out(f"  b = {b}: 1A previsão {v['v1a']}; 1B colchete {v['v1b']}; 1C valor do artigo {v['v1c']}")
    out(f'  7/5: {v2}')
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    open(SAIDA, 'w', encoding='utf-8').write(buf.getvalue())
    print(f'\n(gravado em {SAIDA})')


if __name__ == '__main__':
    main()
