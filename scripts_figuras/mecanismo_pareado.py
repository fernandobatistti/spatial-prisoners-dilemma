"""
Seção 5.2.2–5.2.3 e Tabela 5.4 — confronto pareado dos dois lados de 7/5 e de 8/5.

    python mecanismo_pareado.py            # roda (ou continua) o experimento e imprime o resumo
    python mecanismo_pareado.py --teste    # versão curta (10 sementes, um p por limiar), ~1 min
    python mecanismo_pareado.py --resumo   # só refaz o resumo a partir dos JSON já gravados

Coloque na mesma pasta de engine_v2.py e varredura_limiar_dinamico.py (precisa do Numba).
Tempo estimado da versão completa: 30 a 40 minutos (2400 pares = 4800 realizações em L = 101).
Pode ser interrompido: grava um JSON por (limiar, p) a cada 50 sementes e continua de onde parou.

Protocolo
---------
O mesmo da invasão determinística do Experimento A (Seção 3.4.1), com as constantes lidas de
varredura_limiar_dinamico.py (T_MAX, EPSILON, LADO_COLONIA, SEMENTE_BASE): mu = 0, imitar o
melhor, atualização síncrona, Moore, colônia 9 x 9, L = 101, sementes 2000 a 2399. Para cada
semente e cada p, o MESMO substrato é evoluído, em paralelo e passo a passo, com os dois valores
de b que ficam de cada lado do limiar:

    7/5:  b = 1,367 e 1,45,   p = 0,18; 0,20; 0,22
    8/5:  b = 1,55  e 1,633,  p = 0,12; 0,14; 0,16

Desfecho de cada lado: 1 = alcançou L/2 - 1; 0 = ancorou (ciclo, por hash, ou colônia extinta);
2 = indeciso (T_MAX). Exatamente o critério de varredura_limiar_dinamico.uma_rodada.

O que mede
----------
(a) Tabela 5.4: invasões de cada lado (desfecho = 1; indeciso conta como não invasão), pares
    discordantes "ganhou" (não invadia e passa a invadir ao subir b) e "perdeu", e o valor-p
    exato do teste de McNemar (binomial bilateral sobre os pares discordantes). Também por
    metade da amostra (sementes 2000-2199 e 2200-2399).
(b) Controle: nas sementes 2000-2199, o desfecho tem de coincidir, semente a semente, com o
    gravado no Experimento A (limiar_dinamico_v3_moore1_eps1e-05_n09, L = 101).
(c) Primeira divergência (§5.2.2): no primeiro passo em que as duas trajetórias diferem, cada
    sítio divergente é classificado pelo seu estado no passo anterior (idêntico nos dois lados):
        retirada no b maior   era C, vira D só com o b maior
        avanço só no b menor  era D, vira C só com o b menor
        (e as duas combinações inversas, que não deveriam aparecer).
    Relata-se, entre as realizações cujo desfecho muda, em quantas TODOS os sítios divergentes
    são "retirada no b maior", e a distribuição do instante da primeira divergência.
(d) Compactação da frente (§5.2.3): no estado final das realizações que ANCORARAM (desfecho 0),
    os "cooperadores da frente" são os cooperadores do aglomerado da semente com ao menos um
    vizinho desertor; mede-se o número médio de vizinhos cooperadores deles e a fração com pelo
    menos quatro, somando todos os sítios de frente das realizações ancoradas (média por sítio).
    Nas sementes que ancoram dos dois lados, dá também a diferença entre os dois lados com a banda de
    68% da reamostragem das 400 sementes (1000 vezes), cada uma levando os seus três valores de p.

Saída: resultados_verificacao/mecanismo_pareado/<limiar>_p<p>.json (bruto, por semente) e
resultados_verificacao/mecanismo_pareado.txt (resumo, o mesmo texto impresso).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.stats import binomtest

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import varredura_limiar_dinamico as V       # constantes e configuração do Experimento A
motor = V.motor

TESTE = '--teste' in sys.argv
SO_RESUMO = '--resumo' in sys.argv

L = 101
LIMIARES = [('7-5', 1.367, 1.45, [0.18, 0.20, 0.22]),
            ('8-5', 1.55, 1.633, [0.12, 0.14, 0.16])]
SEMENTES = list(range(V.SEMENTE_BASE, V.SEMENTE_BASE + 400))
METADE = V.SEMENTE_BASE + 200            # sementes < METADE já existem no Experimento A
if TESTE:
    LIMIARES = [(n, b1, b2, ps[1:2]) for n, b1, b2, ps in LIMIARES]
    SEMENTES = SEMENTES[:10]
SAIDA = os.path.join(AQUI, 'resultados_verificacao')
PASTA = os.path.join(SAIDA, 'mecanismo_pareado' + ('_teste' if TESTE else ''))
BLOCO = 50
CATEG = ['retirada_b_maior', 'avanco_so_b_menor', 'retirada_b_menor', 'avanco_so_b_maior']

linhas = []


def out(s=''):
    print(s, flush=True)
    linhas.append(s)


def _hash(grid):
    return hashlib.blake2b(grid.astype(np.int8).tobytes(), digest_size=16).digest()


def matriz(b):
    return np.array([[1.0, 0.0], [b, V.EPSILON]], dtype=np.float64)


def frente(grid, comp, nc):
    """Cooperadores do aglomerado da semente com ao menos um vizinho desertor."""
    C, D = motor.INDICE_C, motor.INDICE_D
    eh_c = (grid == C) & comp
    eh_d = grid == D
    viz_d = np.zeros(grid.shape, bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                viz_d |= np.roll(np.roll(eh_d, dr, 0), dc, 1)
    f = eh_c & viz_d
    k = nc[f]
    return int(k.sum()), int(f.sum()), int((k >= 4).sum())


def par(p, b_lo, b_hi, semente, dirs):
    """Evolui o mesmo substrato com b_lo e b_hi em paralelo. Devolve dict com os desfechos."""
    np.random.seed(semente)
    grid0, _, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
    ativo, ell, ux, uy = motor.construir_substrato(grid0, colonia, origem, L, dirs)
    comp = ell >= 0
    borda = comp & (np.maximum(np.abs(ux), np.abs(uy)) >= L // 2 - 1)
    C = motor.INDICE_C
    di = np.zeros((1, 1), np.int32)
    du = np.zeros((1, 1))
    lados = []
    for b in (b_lo, b_hi):
        lados.append(dict(PM=matriz(b), grid=grid0.copy(), vistos={_hash(grid0)}, cod=None, t=V.T_MAX,
                          nc=None))
    t_div, cat = None, dict.fromkeys(CATEG, 0)
    for t in range(1, V.T_MAX + 1):
        for lado in lados:
            if lado['cod'] is not None:
                continue
            PM = lado['PM']
            nc, _, pay = motor.censo_e_payoff_numba(lado['grid'], L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], dirs)
            g = motor.escolha_racional_numba(lado['grid'], pay, L, 0.0, 0.0, dirs, di, du)
            g[~ativo] = motor.INDICE_BURACO
            lado['prev'] = lado['grid']
            lado['grid'] = g
            X = (g == C) & comp
            if (X & borda).any():
                lado['cod'], lado['t'] = 1, t
            elif not X.any():
                lado['cod'], lado['t'] = 0, t
            else:
                h = _hash(g)
                if h in lado['vistos']:
                    lado['cod'], lado['t'] = 0, t
                else:
                    lado['vistos'].add(h)
        # primeira divergência: só pode acontecer enquanto os dois lados ainda estão idênticos
        if t_div is None and 'prev' in lados[0] and 'prev' in lados[1] and lados[0]['t'] >= t \
                and lados[1]['t'] >= t:
            g_lo, g_hi = lados[0]['grid'], lados[1]['grid']
            dif = g_lo != g_hi
            if dif.any():
                t_div = t
                ant = lados[0]['prev']
                era_c = ant == C
                lo_c, hi_c = g_lo == C, g_hi == C
                cat['retirada_b_maior'] = int((dif & era_c & lo_c & ~hi_c).sum())
                cat['retirada_b_menor'] = int((dif & era_c & ~lo_c & hi_c).sum())
                cat['avanco_so_b_menor'] = int((dif & ~era_c & lo_c & ~hi_c).sum())
                cat['avanco_so_b_maior'] = int((dif & ~era_c & ~lo_c & hi_c).sum())
        if all(lado['cod'] is not None for lado in lados):
            break
    res = dict(semente=semente, t_div=t_div, div=cat)
    for nome, lado in zip(('lo', 'hi'), lados):
        cod = 2 if lado['cod'] is None else lado['cod']
        res[f'cod_{nome}'] = cod
        res[f't_{nome}'] = lado['t']
        if cod == 0:
            nc, _, _ = motor.censo_e_payoff_numba(lado['grid'], L, 1.0, 0.0, 1.0, 0.0, dirs)
            res[f'frente_{nome}'] = frente(lado['grid'], comp, nc)
        else:
            res[f'frente_{nome}'] = None
    return res


def arquivo(nome, p):
    return os.path.join(PASTA, f'{nome}_p{p:.2f}.json')


def rodar():
    os.makedirs(PASTA, exist_ok=True)
    dirs = motor.gerar_vizinhanca('moore', 1)
    V.configurar_motor(LIMIARES[0][1])        # fixa a configuração do motor (b é passado à parte)
    inicio = time.time()
    for nome, b_lo, b_hi, ps in LIMIARES:
        for p in ps:
            arq = arquivo(nome, p)
            reg = json.load(open(arq)) if os.path.exists(arq) else []
            feitas = {r['semente'] for r in reg}
            faltam = [s for s in SEMENTES if s not in feitas]
            if not faltam:
                continue
            t0 = time.time()
            for i, s in enumerate(faltam, 1):
                reg.append(par(p, b_lo, b_hi, s, dirs))
                if i % BLOCO == 0 or i == len(faltam):
                    with open(arq + '.tmp', 'w') as f:
                        json.dump(reg, f)
                    os.replace(arq + '.tmp', arq)
                    print(f'  {nome} p={p:.2f}: {len(reg)}/{len(SEMENTES)} sementes '
                          f'({time.time() - t0:.0f} s neste ponto, {(time.time() - inicio) / 60:.1f} min no total)',
                          flush=True)


def resumo():
    exp_a = {}
    for nome, b_lo, b_hi, ps in LIMIARES:
        for b in (b_lo, b_hi):
            arq = os.path.join(V.PASTA, f'resultados_b{b:.4f}.json')
            exp_a[b] = json.load(open(arq)) if os.path.exists(arq) else {}

    out('=' * 104)
    out('CONFRONTO PAREADO NOS DOIS LADOS DE 7/5 E 8/5 (L = %d, sementes %d-%d)'
        % (L, SEMENTES[0], SEMENTES[-1]))
    out('=' * 104)
    out('')
    out('(a) TABELA 5.4 — invasões (desfecho = 1; indeciso = não invasão) e teste de McNemar exato')
    out(f"{'limiar':>6} {'p':>5} | {'n':>4} {'antes':>6} {'depois':>6} {'ganhou':>6} {'perdeu':>6} {'valor-p':>9}"
        f" | {'1ª metade g/p':>13} {'2ª metade g/p':>13} | {'indecisos lo/hi':>15}")
    tudo = {}
    for nome, b_lo, b_hi, ps in LIMIARES:
        for p in ps:
            reg = sorted(json.load(open(arquivo(nome, p))), key=lambda r: r['semente'])
            tudo[(nome, p)] = reg
            lo = np.array([r['cod_lo'] for r in reg])
            hi = np.array([r['cod_hi'] for r in reg])
            sem = np.array([r['semente'] for r in reg])
            g = (lo != 1) & (hi == 1)
            q = (lo == 1) & (hi != 1)
            pv = binomtest(int(g.sum()), int(g.sum() + q.sum()), 0.5).pvalue if (g.sum() + q.sum()) else 1.0
            m1 = sem < METADE
            out(f"{nome.replace('-', '/'):>6} {p:5.2f} | {len(reg):>4} {int((lo == 1).sum()):>6} {int((hi == 1).sum()):>6} "
                f"{int(g.sum()):>6} {int(q.sum()):>6} {pv:9.2g} | {int(g[m1].sum()):>6}/{int(q[m1].sum()):<6} "
                f"{int(g[~m1].sum()):>6}/{int(q[~m1].sum()):<6} | {int((lo == 2).sum()):>7}/{int((hi == 2).sum()):<7}")

    out('')
    out('(b) CONTROLE — sementes do Experimento A (2000-2199): desfecho idêntico ao gravado?')
    for nome, b_lo, b_hi, ps in LIMIARES:
        for p in ps:
            for lado, b in (('lo', b_lo), ('hi', b_hi)):
                chave = f'L{L}_p{p:.4f}'
                ref = exp_a[b].get(chave, {}).get('alc', [])
                reg = [r for r in tudo[(nome, p)] if r['semente'] < METADE]
                pares = [(r[f'cod_{lado}'], ref[r['semente'] - V.SEMENTE_BASE]) for r in reg
                         if r['semente'] - V.SEMENTE_BASE < len(ref)]
                iguais = sum(a == b_ for a, b_ in pares)
                out(f'  b = {b:<6} p = {p:.2f}: {iguais}/{len(pares)} idênticos' +
                    ('' if iguais == len(pares) else '   <- VERIFICAR'))

    out('')
    out('(c) PRIMEIRA DIVERGÊNCIA entre as duas trajetórias (§5.2.2)')
    for nome, b_lo, b_hi, ps in LIMIARES:
        regs = [r for p in ps for r in tudo[(nome, p)]]
        muda = [r for r in regs if r['cod_lo'] != r['cod_hi']]
        com_div = [r for r in regs if r['t_div'] is not None]
        def so_ret(r):
            c = r['div']
            return c['retirada_b_maior'] > 0 and sum(c.values()) == c['retirada_b_maior']
        tot = {k: sum(r['div'][k] for r in muda) for k in CATEG}
        td = np.array([r['t_div'] for r in muda], float)
        out(f"  {nome.replace('-', '/')}: {len(muda)} realizações mudam de desfecho; em {sum(so_ret(r) for r in muda)} "
            f"delas TODOS os sítios da 1ª divergência são retirada no b maior; em "
            f"{sum(r['div']['retirada_b_maior'] > 0 for r in muda)} há ao menos uma retirada no b maior")
        out(f'       sítios divergentes (nessas realizações): {tot}')
        if len(td):
            out(f'       instante da 1ª divergência: mediana {np.median(td):.0f}, máximo {td.max():.0f}, '
                f'{np.mean(td <= 20) * 100:.0f}% até t = 20')
        out(f'       (todas as realizações com alguma divergência, mudando ou não o desfecho: {len(com_div)}; '
            f'só retirada no b maior em {sum(so_ret(r) for r in com_div)})')

    out('')
    out('(d) FRENTE NO ESTADO ANCORADO (§5.2.3): vizinhos cooperadores dos cooperadores da frente')
    out(f"  {'b':>6} {'p':>5} | {'ancoradas':>9} {'sítios de frente':>16} {'<k>':>7} {'k >= 4':>7}")
    por_b = {}
    for nome, b_lo, b_hi, ps in LIMIARES:
        for p in ps:
            for lado, b in (('lo', b_lo), ('hi', b_hi)):
                fs = [r[f'frente_{lado}'] for r in tudo[(nome, p)] if r[f'frente_{lado}']]
                sk, nf, n4 = (sum(f[i] for f in fs) for i in range(3))
                acc = por_b.setdefault(b, [0, 0, 0, 0])
                acc[0] += len(fs); acc[1] += nf; acc[2] += sk; acc[3] += n4
                if nf:
                    out(f'  {b:>6} {p:5.2f} | {len(fs):>9} {nf:>16} {sk / nf:7.3f} {100 * n4 / nf:6.1f}%')
    out('  somando os três p de cada b:')
    for b, (na, nf, sk, n4) in sorted(por_b.items()):
        if nf:
            out(f'  {b:>6}  todos | {na:>9} {nf:>16} {sk / nf:7.3f} {100 * n4 / nf:6.1f}%')
    out('  pareado: só as sementes que ancoram dos DOIS lados do limiar (mesmo substrato), três p somados:')
    for nome, b_lo, b_hi, ps in LIMIARES:
        regs = [r for p in ps for r in tudo[(nome, p)] if r['frente_lo'] and r['frente_hi']]
        for lado, b in (('lo', b_lo), ('hi', b_hi)):
            sk, nf, n4 = (sum(r[f'frente_{lado}'][i] for r in regs) for i in range(3))
            if nf:
                out(f'  {b:>6}  par.  | {len(regs):>9} {nf:>16} {sk / nf:7.3f} {100 * n4 / nf:6.1f}%')
    out('  diferença pareada (b maior menos b menor), ± meia largura da banda de 68% de 1000 reamostragens das sementes:')
    for nome, b_lo, b_hi, ps in LIMIARES:
        S = np.zeros((len(SEMENTES), 6))
        for p in ps:
            for r in tudo[(nome, p)]:
                if r['frente_lo'] and r['frente_hi']:
                    S[r['semente'] - SEMENTES[0]] += list(r['frente_lo']) + list(r['frente_hi'])

        def dif(M):
            return M[3] / M[4] - M[0] / M[1], 100 * (M[5] / M[4] - M[2] / M[1])
        if S[:, 1].sum() == 0:
            continue
        rng = np.random.default_rng(20261223)
        d0 = dif(S.sum(0))
        B = np.array([dif(S[rng.integers(0, len(S), len(S))].sum(0)) for _ in range(1000)])
        meia = (np.percentile(B, 84, axis=0) - np.percentile(B, 16, axis=0)) / 2
        out(f"  {nome.replace('-', '/'):>6}: <k>: {d0[0]:+.3f} ± {meia[0]:.3f}; k >= 4: {d0[1]:+.1f} ± {meia[1]:.1f} "
            f'pontos percentuais ({int((S[:, 1] > 0).sum())} sementes distintas)')
    out('=' * 104)

    os.makedirs(SAIDA, exist_ok=True)
    nome_txt = 'mecanismo_pareado' + ('_teste' if TESTE else '') + '.txt'
    with open(os.path.join(SAIDA, nome_txt), 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f'\n  -> {os.path.join(SAIDA, nome_txt)}')


if __name__ == '__main__':
    if not SO_RESUMO:
        rodar()
    resumo()
