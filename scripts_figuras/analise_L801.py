"""
Análise da Fase 1: o limiar dinâmico com L = 801 em b = 1,07 e 1,29. Não simula nada.

    python analise_L801.py

Lê:
  limiar_dinamico_v3_moore1_eps1e-05_n09/resultados_b1.0700.json e _b1.2900.json
      (L = 51, 101, 201 e 401, grade de passo 0,02, teto 3000);
  testes_banca_moore1_eps1e-05/F_grade_fina.jsonl (b = 1,07, L = 401, passo 0,0025);
  limiar_dinamico_L801_moore1_eps1e-05_n09/resultados_L801.jsonl (varredura_L801.py).
Usa os mesmos estimadores da Tabela 5.1 (meia_altura, cruzamento e extrapolar de
fig_5_01_03_limiar_dinamico.py) e o mesmo bootstrap sobre sementes (1000 reamostragens, mesmo
conjunto de índices em todos os p de um tamanho, tamanhos reamostrados de forma independente).

Imprime, para cada b:
  1. P_alc em L = 401 e 801 nos p da Fase 1, com o número de indecisos e de decisões depois de t = 3000;
  2. o teste fora da amostra: o ajuste da Eq. (5.1) com L = 51 a 401 (o da Tabela 5.1) prevê
     p_1/2(801); a previsão é comparada com o valor medido;
  3. o cruzamento do território entre L = 401 e 801 (a nova estimativa inferior);
  4. a extrapolação com os cinco tamanhos (a nova estimativa superior) e o p*_c resultante, com a
     incerteza definida como na Tabela 5.1;
  5. a sensibilidade ao teto: as mesmas grandezas de L = 801 com teto de 3000 e de 6000 passos.
Grava tudo em resultados_verificacao/analise_L801.txt.
"""
import collections
import io
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import fig_5_01_03_limiar_dinamico as F   # noqa: E402  (só os estimadores; não desenha nada)

PASTA_A = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')
ARQ_FINA = os.path.join(AQUI, 'testes_banca_moore1_eps1e-05', 'F_grade_fina.jsonl')
ARQ_801 = os.path.join(AQUI, 'limiar_dinamico_L801_moore1_eps1e-05_n09', 'resultados_L801.jsonl')
SAIDA = os.path.join(AQUI, 'resultados_verificacao', 'analise_L801.txt')
BS = (1.07, 1.29)
TAMANHOS_A = (51, 101, 201, 401)
N_BOOT = 1000
rng = np.random.default_rng(11)
buf = io.StringIO()


def out(s=''):
    print(s)
    buf.write(s + '\n')


# ==============================================================================
# LEITURA: para cada (b, L), {p: dict(alc, frac, t)} com as sementes alinhadas pelo índice s
# ==============================================================================
def de_registros(regs, n=400):
    """Lista de registros {s, alc, frac, t} -> arrays alinhados por semente (NaN onde falta)."""
    alc, frac, t = np.full(n, -1), np.full(n, np.nan), np.full(n, -1)
    for r in regs:
        alc[r['s']], frac[r['s']], t[r['s']] = r['alc'], r['frac'], r['t']
    return dict(alc=alc, frac=frac, t=t)


def carregar(arq_801):
    D = {b: collections.defaultdict(dict) for b in BS}
    for b in BS:
        d = json.load(open(os.path.join(PASTA_A, f'resultados_b{b:.4f}.json'), encoding='utf-8'))
        for k, e in d.items():
            if k.startswith('_'):
                continue
            D[b][e['L']][round(e['p'], 4)] = dict(alc=np.array(e['alc']), frac=np.array(e['frac']),
                                                  t=np.array(e['t']), fonte='grossa')
    fina = collections.defaultdict(list)
    if os.path.exists(ARQ_FINA):
        for l in open(ARQ_FINA, encoding='utf-8'):
            if l.strip():
                r = json.loads(l)
                fina[(r['L'], round(r['p'], 4))].append(r)
    novos = collections.defaultdict(list)
    if not os.path.exists(arq_801):
        sys.exit(f'[ERRO] não achei {arq_801}: rode antes python varredura_L801.py')
    for l in open(arq_801, encoding='utf-8'):
        if l.strip():
            r = json.loads(l)
            novos[(r['b'], r['L'], round(r['p'], 4))].append(r)
    conferencia = []
    for (b, L, p), regs in novos.items():
        D[b][L][p] = dict(de_registros(regs), fonte='Fase 1')
    for (L, p), regs in fina.items():                 # grade fina: só b = 1,07, só para L = 401
        if L != 401:
            continue
        x = de_registros(regs)
        if p in D[1.07][401]:                         # p presente nas duas grades: devem coincidir
            g = D[1.07][401][p]
            conferencia.append((p, bool(np.array_equal(g['alc'], x['alc']) and np.array_equal(g['t'], x['t']))))
        else:
            D[1.07][401][p] = dict(x, fonte='fina')
    return D, conferencia


def sementes_validas(dados_L, ps):
    """Índices das sementes presentes em todos os p dados (para rodadas ainda incompletas)."""
    ok = np.ones(400, bool)
    for p in ps:
        ok &= dados_L[p]['alc'] >= 0
    return np.where(ok)[0]


def alcance(e, idx, horizonte):
    return (e['alc'][idx] == 1) & (e['t'][idx] <= horizonte)


def p_meia(dados_L, ps, idx, horizonte):
    return F.meia_altura(ps, [alcance(dados_L[p], idx, horizonte).mean() for p in ps])


def wilson(k, n, z=1.0):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(c - h, 0.0), min(c + h, 1.0)


def fmt(v, casas=4):
    return 'n/d' if v is None or not np.isfinite(v) else f'{v:.{casas}f}'


# ==============================================================================
# ANÁLISE DE UM VALOR DE b
# ==============================================================================
def analisar(b, D, resumo_51):
    out('\n' + '=' * 100)
    out(f'b = {b}')
    out('=' * 100)
    grossa = {L: sorted(p for p, e in D[b][L].items() if e['fonte'] == 'grossa') for L in TAMANHOS_A}
    p801 = sorted(D[b][801])
    p401 = sorted(D[b][401])
    comuns = [p for p in p801 if p in D[b][401]]
    idxA = {L: sementes_validas(D[b][L], grossa[L]) for L in TAMANHOS_A}
    i801 = sementes_validas(D[b][801], p801)
    i401c = sementes_validas(D[b][401], comuns)
    out(f'sementes usadas: L = 51 a 401 (grade grossa): {[len(idxA[L]) for L in TAMANHOS_A]}; '
        f'L = 801: {len(i801)} (de 400)')

    # 1. P_alc
    out('\n1. Probabilidade de alcance nos p da Fase 1 (teto 6000 em L = 801; 3000 nos dados antigos)')
    out(f"   {'L':>4} {'p':>6} | {'n':>4} {'P_alc':>6} {'intervalo 68%':>15} | {'indec.':>6} | "
        f"{'decididas depois de t=3000':>26} | origem")
    for L, ps in ((401, comuns), (801, p801)):
        for p in ps:
            e = D[b][L][p]
            idx = i401c if L == 401 else i801
            a, t = e['alc'][idx], e['t'][idx]
            k = int((a == 1).sum())
            lo, hi = wilson(k, len(idx))
            out(f"   {L:4d} {p:6.3f} | {len(idx):4d} {k / max(len(idx), 1):6.3f} [{lo:5.3f}, {hi:5.3f}] | "
                f"{int((a == 2).sum()):6d} | {int(((a != 2) & (t > 3000)).sum()):26d} | {e['fonte']}")

    # 2. previsão do ajuste de quatro tamanhos (o da Tabela 5.1) para p_1/2(801)
    y4 = [p_meia(D[b][L], grossa[L], idxA[L], 10 ** 9) for L in TAMANHOS_A]
    pc4, a4, x4 = F.extrapolar(TAMANHOS_A, y4)
    prev = pc4 + a4 * 801.0 ** (-x4)
    med = p_meia(D[b][801], p801, i801, 10 ** 9)
    prevs, meds = [], []
    for _ in range(N_BOOT):
        yk = [p_meia(D[b][L], grossa[L], rng.choice(idxA[L], len(idxA[L])), 10 ** 9) for L in TAMANHOS_A]
        if all(v is not None for v in yk):
            pk, ak, xk = F.extrapolar(TAMANHOS_A, yk)
            if np.isfinite(pk):
                prevs.append(pk + ak * 801.0 ** (-xk))
        mk = p_meia(D[b][801], p801, rng.choice(i801, len(i801)), 10 ** 9)
        if mk is not None:
            meds.append(mk)
    plo, phi = F.banda(prevs)
    mlo, mhi = F.banda(meds)
    out('\n2. Teste fora da amostra: p_1/2(801)')
    out(f'   ajuste com L = 51 a 401 (Tabela 5.1): p*_c = {fmt(pc4)}, a = {a4:.3f}, x = {x4:.3f}')
    out(f'   previsto p_1/2(801) = {fmt(prev)}  (68%: {fmt(plo)} a {fmt(phi)})')
    if med is None:
        out(f'   medido   p_1/2(801) = n/d: P_alc de L = 801 não cruza 1/2 dentro da grade {p801};'
            ' mande esta saída, porque a grade precisa ser ampliada')
    else:
        out(f'   medido   p_1/2(801) = {fmt(med)}  (68%: {fmt(mlo)} a {fmt(mhi)})  grade de L = 801: {p801}')
    if med is not None and np.isfinite(prev):
        s = np.hypot(0.5 * (phi - plo), 0.5 * (mhi - mlo))
        out(f'   medido - previsto = {med - prev:+.4f}  ({(med - prev) / s:+.1f} vezes a meia largura combinada)')
    med2 = p_meia(D[b][801], [p for p in p801 if abs(round(p * 50) - p * 50) < 1e-6],
                  i801, 10 ** 9)
    out(f'   o mesmo medido só nos p da grade de passo 0,02: {fmt(med2)}')

    # 3. cruzamento do território entre 401 e 801
    def terr(L, ps, idx):
        return [np.nanmean(D[b][L][p]['frac'][idx]) for p in ps]
    cz = F.cruzamento(comuns, terr(401, comuns, i401c), terr(801, comuns, i801))
    czb = [F.cruzamento(comuns, terr(401, comuns, rng.choice(i401c, len(i401c))),
                        terr(801, comuns, rng.choice(i801, len(i801)))) for _ in range(N_BOOT)]
    clo, chi = F.banda(czb)
    antigos = resumo_51.get(f'{b:g}', {})
    inf_ant = antigos.get('inferior', {}).get('p', np.nan)
    out('\n3. Estimativa inferior: cruzamento do território entre L = 401 e 801')
    out(f'   p comuns: {comuns}')
    if cz is None:
        out(f'   cruzamento (401, 801) = n/d: os territórios não trocam de ordem nos p {comuns};'
            f' o (201, 401) da Tabela 5.1 era {fmt(inf_ant)}')
    else:
        out(f'   cruzamento (401, 801) = {fmt(cz)}  (68%: {fmt(clo)} a {fmt(chi)});  '
            f'o (201, 401) da Tabela 5.1 era {fmt(inf_ant)}')

    # 4. extrapolação com cinco tamanhos e o novo p*_c
    Ls5 = list(TAMANHOS_A) + [801]
    y5 = y4 + [med]
    pc5, a5, x5 = F.extrapolar(Ls5, y5) if med is not None else (np.nan, np.nan, np.nan)
    sup5 = []
    for _ in range(N_BOOT):
        yk = [p_meia(D[b][L], grossa[L], rng.choice(idxA[L], len(idxA[L])), 10 ** 9) for L in TAMANHOS_A]
        yk.append(p_meia(D[b][801], p801, rng.choice(i801, len(i801)), 10 ** 9))
        if all(v is not None for v in yk):
            pk, _, _ = F.extrapolar(Ls5, yk)
            if np.isfinite(pk):
                sup5.append(pk)
    slo, shi = F.banda(sup5)
    out('\n4. Estimativa superior com cinco tamanhos e o novo p*_c')
    out('   p_1/2(L): ' + ', '.join(f'{L}: {fmt(v)}' for L, v in zip(Ls5, y5)))
    if np.isfinite(pc5):
        out(f'   extrapolação com L = 51 a 801: {fmt(pc5)}  (68%: {fmt(slo)} a {fmt(shi)}), '
            f'x = {x5:.3f}, a = {a5:.3f}')
    else:
        out('   extrapolação com L = 51 a 801: n/d (falta p_1/2(801))')
    if cz is not None and np.isfinite(pc5):
        pc = 0.5 * (cz + pc5)
        sist = 0.5 * abs(pc5 - cz)
        est = max(0.5 * (chi - clo), 0.5 * (shi - slo))
        out(f'   p*_c (cinco tamanhos) = {pc:.4f} ± {sist + est:.4f}  '
            f'(sistemática {sist:.4f}, estatística {est:.4f})')
        out(f"   p*_c da Tabela 5.1 (quatro tamanhos) = {antigos.get('pc', np.nan):.4f} ± "
            f"{antigos.get('sist', np.nan) + antigos.get('estat', np.nan):.4f}")

    # 5. sensibilidade ao teto em L = 801
    out('\n5. Sensibilidade ao teto de passos em L = 801')
    tarde = alc_tarde = 0
    for p in p801:
        a, t = D[b][801][p]['alc'][i801], D[b][801][p]['t'][i801]
        tarde += int(((a != 2) & (t > 3000)).sum())
        alc_tarde += int(((a == 1) & (t > 3000)).sum())
    out(f'   decisões depois de t = 3000, somadas sobre os p: {tarde} (alcances: {alc_tarde}; '
        f'ancoramentos: {tarde - alc_tarde})')
    for H in (3000, 6000):
        Ps = [alcance(D[b][801][p], i801, H).mean() for p in p801]
        out(f'   teto {H}: P_alc = ' + ', '.join(f'{p:.2f}: {v:.3f}' for p, v in zip(p801, Ps)) +
            f';  p_1/2(801) = {fmt(F.meia_altura(p801, Ps))}')


def main():
    arq = ARQ_801
    if '--arquivo' in sys.argv:
        arq = sys.argv[sys.argv.index('--arquivo') + 1]
    D, conf = carregar(arq)
    out('ANÁLISE DA FASE 1 (L = 801)')
    out(f'dados de L = 801: {arq}')
    if conf:
        out('conferência grade grossa x grade fina em L = 401 (b = 1,07), mesmas sementes: ' +
            ', '.join(f"{p}: {'igual' if ok else 'DIFERENTE'}" for p, ok in sorted(conf)))
    resumo_51 = json.load(open(os.path.join(PASTA_A, 'analise_resumo.json'), encoding='utf-8'))
    for b in BS:
        if 801 in D[b] and D[b][801]:
            analisar(b, D, resumo_51)
        else:
            out(f'\nb = {b}: ainda não há dados de L = 801')
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    open(SAIDA, 'w', encoding='utf-8').write(buf.getvalue())
    print(f'\n(gravado em {SAIDA})')


if __name__ == '__main__':
    main()
