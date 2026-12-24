"""
tabelas_limiar.py — as tabelas do limiar dinâmico, montadas a partir dos dados gravados. Não simula nada.

    python tabelas_limiar.py                  # tudo o que os dados permitirem (minutos: reamostragens)
    python tabelas_limiar.py --experimentos   # só a tabela das grades (segundos)
    python tabelas_limiar.py --conferir       # confere as grades da Figura 3.3 contra os arquivos de dados

1. As grades (Figura fig:grades-limiar do Capítulo 3, desenhada por fig_3_grades_limiar.py; a lista exata só
   aqui, fora do texto): os valores de p simulados em cada b e L, com
   400 realizações por ponto. São montadas de dois modos: a partir dos parâmetros dos programas que rodaram
   (varredura_limiar_dinamico.py, varredura_L801.py, testes_estresse.py, testes_degraus.py e teste5.py, e
   as grades fixadas em resultados_verificacao/), copiados abaixo; e a partir dos pontos que estão nos
   arquivos de dados, pela mesma leitura de analise_teste5.py. Os dois modos têm de dar o mesmo resultado;
   a tabela impressa é a dos dados, quando existem.
2. O limiar: para cada b, o cruzamento do território dos dois maiores tamanhos (estimativa inferior), a cota
   p0, quantas das 400 realizações seguem indecisas em p0, no tamanho que dá a cota (onde são zero, a cota
   vale para qualquer teto), a cota para qualquer teto, a extrapolação da meia altura e a estimativa de ponto
   (ponto médio ± barra). As indecisas e a cota para qualquer teto usam os desfechos do Teste 6 (teste6.py),
   que refez, por ciclos locais e com teto de 100 000 passos, todas as que o motor deixou indecisas nos seis b
   com sete tamanhos. A cota sem teto de antes, só com os desfechos do motor, continua impressa e no JSON. A
   restrição do ajuste (0 <= p_1/2(inf) <= min_L p_1/2(L) e a > 0) é dada como ativa quando o melhor ajuste na
   mesma grade de psi, sem ela, a viola: a extrapolação fica então no limite permitido, junto da menor meia
   altura. Cada estimativa é calculada uma
   única vez, com o mesmo código de reamostragem do resumo de analise_teste5.py (610 + i com sete tamanhos,
   630 + i com seis), e por isso reproduz aquele resumo. Nos b só com L = 51 a 401, os valores da Tabela
   5.1 (fig_5_01_03_limiar_dinamico.py).
3. Por tamanho: a meia altura p_1/2(L) e o cruzamento de cada par de tamanhos consecutivos, com as bandas
   de 68% da reamostragem das sementes (códigos 700 + i e 720 + i, novos; não mudam nenhuma outra conta).
4. Os degraus: em cada limiar k/m que separa dois valores de b com os sete tamanhos (5/4 com b = 1,07 e 1,29,
   como em analise_teste5.py), a diferença das estimativas de ponto contra a soma das barras (com veredito só
   em 4/3 e 3/2, como na regra 4G do Teste 4; nos outros, descritiva) e a folga entre os intervalos sem
   ajuste [a1, b1] e [a2, b2], com a cota p0 e com a de qualquer teto: max(a1, a2) - min(b1, b2), a distância entre eles
   quando se separam e menos a sobreposição quando se sobrepõem. Até 21/12/2026 era max(a1 - b2, a2 - b1),
   que só difere quando um intervalo contém o outro (em 5/4, sem teto).

Tetos nas estimativas: 3000 passos até L = 401, 6000 em 801, 12 000 em 1601 e 24 000 em 3201, com as
indecisas contadas como não alcance (convenção da Tabela 5.1). L = 3201 só entra num b quando os seus pontos
têm as 400 sementes.

Grava em resultados_verificacao/: tabelas_limiar.txt (o que imprime), tabelas_limiar.tex (os corpos LaTeX das
tabelas, no formato da dissertação) e tabelas_limiar.json (os mesmos números, lidos pelas Figuras 5.2 e 5.3,
fig_5_02_diagrama_limiar.py e fig_5_03_estimadores_L.py). No fim, confere as três tabelas do limiar no
Capítulo 5 (os blocos entre "% INÍCIO: gerado por tabelas_limiar.py (nome)" e "% FIM: ...") contra as que
acabou de gerar: IGUAL, DIFERENTE ou AUSENTE.
"""
import collections
import glob
import io
import json
import os
import re
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
VERIF = os.path.join(AQUI, 'resultados_verificacao')
PASTA_T6 = os.path.join(AQUI, 'teste6_moore1_eps1e-05_n09')      # os desfechos do Teste 6 (teste6.py)
MARCA_INI = '% INÍCIO: gerado por tabelas_limiar.py --experimentos'
MARCA_FIM = '% FIM: gerado por tabelas_limiar.py --experimentos'

N = 400
B_TODOS = (1.07, 1.155, 1.183, 1.225, 1.24, 1.29, 1.367, 1.45, 1.55, 1.633, 1.70)
B_SEIS = (1.07, 1.29, 1.367, 1.45, 1.55, 1.633)
QUATRO = (51, 101, 201, 401)
SEIS = (51, 101, 201, 401, 801, 1601)
SETE = SEIS + (3201,)
TETO_L = {51: 3000, 101: 3000, 201: 3000, 401: 3000, 801: 6000, 1601: 12000, 3201: 24000}
P_C = 0.592746
# Os degraus: os dois valores de b de cada lado. Em 5/4, o de b = 1,07, que tem os sete tamanhos (8/7, 7/6 e
# 6/5 não movem o limiar, Tabela 5.2), como em analise_teste5.py; b = 1,24 só tem L = 51 a 401.
DEGRAUS = (('5/4', 1.07, 1.29), ('4/3', 1.29, 1.367), ('7/5', 1.367, 1.45), ('3/2', 1.45, 1.55),
           ('8/5', 1.55, 1.633))
REGRA_4G = ('4/3', '3/2')   # os degraus com veredito no PREREGISTRO_teste4.md; nos outros, a comparação é descritiva
INTERVALO_KM = {1.07: '$1$--$8/7$', 1.155: '$8/7$--$7/6$', 1.183: '$7/6$--$6/5$', 1.225: '$6/5$--$5/4$',
                1.24: '$6/5$--$5/4$', 1.29: '$5/4$--$4/3$', 1.367: '$4/3$--$7/5$', 1.45: '$7/5$--$3/2$',
                1.55: '$3/2$--$8/5$', 1.633: '$8/5$--$5/3$', 1.70: '$5/3$--$7/4$'}
COD_MEIA, COD_PAR = 700, 720       # reamostragens novas; as de analise_teste5.py vão de 500 + i a 650 + i
CAP5 = os.path.join(AQUI, '..', 'capitulos', 'cap5_resultados.tex')
BLOCOS = ('limiar', 'tamanho', 'degraus')


def _g(a, b, passo=0.02):
    n = int(round((b - a) / passo))
    return [round(a + k * passo, 4) for k in range(n + 1)]


# ==============================================================================
# AS GRADES, COPIADAS DOS PROGRAMAS QUE RODARAM (conferidas com os dados em grades_dos_dados)
# ==============================================================================
FINA = {1.07: _g(0.28, 0.44), 1.155: _g(0.28, 0.44), 1.183: _g(0.28, 0.44), 1.225: _g(0.28, 0.44),
        1.24: _g(0.28, 0.44), 1.29: _g(0.26, 0.44), 1.367: _g(0.12, 0.32), 1.45: _g(0.12, 0.32),
        1.55: _g(0.06, 0.22), 1.633: _g(0.08, 0.24), 1.70: [0.0, 0.1, 0.2]}   # varredura_limiar_dinamico.P_POR_B
L801 = {1.07: {801: _g(0.34, 0.38, 0.01)},
        1.29: {801: _g(0.34, 0.38, 0.01), 401: [0.35, 0.37]}}                  # varredura_L801.py
T1 = {1.07: {1601: _g(0.350, 0.370, 0.005), 801: [0.355, 0.365]},
      1.29: {1601: _g(0.340, 0.360, 0.005), 801: [0.345, 0.355]}}             # testes_estresse.PONTOS[1]
T4_801 = {1.367: _g(0.17, 0.25, 0.01), 1.45: _g(0.17, 0.25, 0.01), 1.55: _g(0.08, 0.18, 0.01),
          1.633: _g(0.09, 0.19, 0.01), 1.70: [0.0, 0.1, 0.2]}                # testes_degraus.GRADE_801
T4_1601 = {1.367: _g(0.19, 0.23, 0.01), 1.45: _g(0.19, 0.23, 0.01), 1.55: _g(0.12, 0.16, 0.01),
           1.633: _g(0.13, 0.17, 0.01)}                                       # grade_1601_teste4.json
T5A = {1.07: [0.3675], 1.29: [0.365, 0.370, 0.375, 0.380], 1.367: [0.2225, 0.225, 0.2275],
       1.45: [0.2225, 0.225, 0.2275], 1.55: [0.1425, 0.145, 0.1475],
       1.633: [0.1525, 0.155, 0.1575]}                                        # teste5.PONTOS['A'], L = 1601
T5B = {1.55: [0.1325, 0.135, 0.1375], 1.633: [0.1425, 0.145, 0.1475]}        # teste5.PONTOS['B'], 401 a 1601
T5D = {1.07: [0.35, 0.355, 0.36, 0.365, 0.3675, 0.37], 1.29: _g(0.345, 0.365, 0.005),
       1.367: [0.20, 0.21, 0.22, 0.2225, 0.225], 1.45: [0.20, 0.21, 0.22, 0.2225, 0.225],
       1.55: _g(0.13, 0.145, 0.0025), 1.633: _g(0.14, 0.1525, 0.0025)}       # grade_3201_teste5.json

buf = io.StringIO()
tex = io.StringIO()


def out(s=''):
    print(s, flush=True)
    buf.write(s + '\n')


def _grade_json(nome):
    arq = os.path.join(VERIF, nome)
    if not os.path.exists(arq):
        return None
    g = json.load(open(arq, encoding='utf-8'))['grade']
    return {round(float(b), 4): [round(float(p), 4) for p in ps] for b, ps in g.items()}


def grades_dos_parametros():
    G = {b: collections.defaultdict(set) for b in B_TODOS}
    for b, ps in FINA.items():
        for L in QUATRO:
            G[b][L].update(ps)
    for fonte in (L801, T1):
        for b, d in fonte.items():
            for L, ps in d.items():
                G[b][L].update(ps)
    for b, ps in T4_801.items():
        G[b][801].update(ps)
        G[b][401].update(p for p in ps if round(p * 100) % 2 == 1)      # testes_degraus.GRADE_401
    for b, ps in (_grade_json('grade_1601_teste4.json') or T4_1601).items():
        G[b][1601].update(ps)
    for b, ps in T5A.items():
        G[b][1601].update(ps)
    for b, ps in T5B.items():
        for L in (401, 801, 1601):
            G[b][L].update(ps)
    for b, ps in (_grade_json('grade_3201_teste5.json') or T5D).items():
        G[b][3201].update(ps)
    return {b: {L: sorted(round(p, 4) for p in s) for L, s in G[b].items() if s} for b in G}


# ==============================================================================
# OS DADOS: a leitura de analise_teste5.py, estendida aos onze valores de b
# ==============================================================================
def carregar_dados():
    if not os.path.isdir(os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')):
        return None
    import analise_teste5 as AT5

    def _linhas_tolerante(arq):
        # como analise_teste5._linhas, mas ignora uma linha incompleta (a que um programa em andamento,
        # como a Parte D, pode estar gravando no instante da leitura)
        if os.path.exists(arq):
            for linha in open(arq, encoding='utf-8'):
                if linha.strip():
                    try:
                        yield json.loads(linha)
                    except json.JSONDecodeError:
                        print(f'[aviso] linha incompleta ignorada em {os.path.basename(arq)}')
    AT5._linhas = _linhas_tolerante
    pasta = AT5.PASTA_A
    bs = tuple(b for b in B_TODOS if os.path.exists(os.path.join(pasta, f'resultados_b{b:.4f}.json')))
    if not bs:
        return None
    AT5.BS = bs                      # carregar() lê os b de AT5.BS; nada mais de AT5 que use BS é chamado aqui
    D, C = AT5.carregar(com_t5=True)
    # analise_teste5.carregar marca, nos registros sem o campo 'teto', 6000 em L = 801 e 12 000 nos demais
    # tamanhos. Os únicos registros assim fora de L = 801 e 1601 são os de L = 401 de varredura_L801.py
    # (b = 1,29, p = 0,35 e 0,37), que rodaram com teto de 6000 (T_MAX_NOVO), sem marcos: corrige-se o rótulo.
    # Nada muda nas contas de analise_teste5.py, que nunca leem esses pontos com um teto.
    for b in D:
        for L in D[b]:
            if L not in (801, 1601):
                for e in D[b][L].values():
                    if e['fonte'] == 'L801':
                        e['teto'] = 6000
    return dict(AT5=AT5, D=D, C=C, bs=bs)


def grades_dos_dados(dd):
    AT5 = dd['AT5']
    G, n = {}, {}
    for b in dd['bs']:
        G[b], n[b] = {}, {}
        for L in sorted(dd['D'][b]):
            pts = dd['D'][b][L]
            if pts:
                G[b][L] = sorted(pts)
                cont = [AT5.sementes(e) for e in pts.values()]
                n[b][L] = (min(cont), max(cont))
    return G, n


# ==============================================================================
# FORMATAÇÃO
# ==============================================================================
def num(v, casas=None):
    """0.3675 -> 0{,}3675 (sem zeros à direita; ao menos duas casas)."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '---'
    if casas is None:
        s = f'{v:.4f}'.rstrip('0')
        if len(s.split('.')[1]) < 2:
            s = f'{v:.2f}'
    else:
        s = f'{v:.{casas}f}'
    if s in ('0.00', '0.0'):
        return '0'
    return s.replace('.', '{,}')


def passo_de(a, b):
    return round(b - a, 4)


def compactar(ps, minimo=4):
    """Escreve um conjunto de p como faixas a--b (passo) e valores soltos: escolhe, a cada vez, a faixa
    aritmética (de pontos todos presentes) que cobre mais pontos ainda não cobertos; empate: passo maior."""
    S = sorted(round(p, 4) for p in ps)
    conj = set(S)
    passos = sorted({0.1, 0.05, 0.02, 0.01, 0.005, 0.0025}, reverse=True)
    coberto, faixas = set(), []
    while True:
        melhor = None
        for h in passos:
            for p in S:
                if round(p - h, 4) in conj:
                    continue                                   # só faixas maximais
                fx = [p]
                while round(fx[-1] + h, 4) in conj:
                    fx.append(round(fx[-1] + h, 4))
                novos = len(set(fx) - coberto)
                if len(fx) >= minimo and novos > 0:
                    chave = (novos, h)
                    if melhor is None or chave > melhor[0]:
                        melhor = (chave, fx, h)
        if melhor is None:
            break
        _, fx, h = melhor
        faixas.append((fx[0], fx[-1], h))
        coberto |= set(fx)
    soltos = [p for p in S if p not in coberto]
    itens = [((a, -h), f'${num(a)}$--${num(b)}$ (${num(h)}$)') for a, b, h in faixas] + \
            [((p, 0.0), f'${num(p)}$') for p in soltos]
    return '; '.join(t for _, t in sorted(itens))


def bnum(b):
    return num(b, 3) if round(b * 1000) % 10 else num(b, 2)


# ==============================================================================
# 1. AS GRADES
# ==============================================================================
def linhas_grades(G):
    linhas = []
    for b in B_TODOS:
        if b not in G:
            continue
        Gb = G[b]
        comum = set.intersection(*[set(Gb.get(L, [])) for L in QUATRO])
        extra = {L: sorted(set(Gb.get(L, [])) - comum) for L in QUATRO}
        cel = [compactar(comum) if comum else '---',
               compactar(extra[401]) if extra[401] else '---']
        for L in (801, 1601, 3201):
            cel.append(compactar(Gb[L]) if L in Gb else '---')
        linhas.append(f'        ${bnum(b)}$ & ' + ' & '.join(cel) + r' \\')
        for L in (51, 101, 201):
            if extra[L]:
                linhas.append(f'        % ATENÇÃO: b = {b}, L = {L} tem pontos fora da grade comum: {extra[L]}')
    return linhas


def tabela_grades(conferir=False):
    out('1. AS GRADES DE p POR b E L (Figura fig:grades-limiar)')
    out('=' * 100)
    Gp = grades_dos_parametros()
    dd = carregar_dados()
    if dd is None:
        out('  [sem dados nesta pasta: a tabela é a dos parâmetros dos programas]')
        G = Gp
        dif = None
    else:
        Gd, n = grades_dos_dados(dd)
        dif = []
        for b in dd['bs']:
            for L in sorted(set(Gp.get(b, {})) | set(Gd.get(b, {}))):
                a, c = Gp.get(b, {}).get(L, []), Gd.get(b, {}).get(L, [])
                if a != c:
                    dif.append(f'    b = {b}, L = {L}: parâmetros {a}; dados {c}')
        out('  grades dos parâmetros contra os pontos dos arquivos de dados: '
            + ('IGUAIS' if not dif else 'DIFERENTES (abaixo)'))
        for d in dif:
            out(d)
        incomp = [(b, L, v) for b in n for L, v in n[b].items() if v[0] < N]
        if incomp:
            out('  pontos com menos de 400 sementes (a tabela vale quando estiverem completos):')
            for b, L, v in incomp:
                out(f'    b = {b}, L = {L}: de {v[0]} a {v[1]} sementes por ponto')
        else:
            out('  todos os pontos com 400 sementes')
        G = Gd
    linhas = linhas_grades(G)
    bloco = '\n'.join([MARCA_INI] + linhas + [MARCA_FIM])
    out()
    out(bloco)
    tex.write('% Grades do limiar (Figura fig:grades-limiar; a lista exata não está no texto)\n' + bloco + '\n\n')
    if conferir:
        if dif is None:
            out('\n[conferir] sem os arquivos de dados nesta pasta: nada a conferir')
        else:
            out('\n[conferir] grades da Figura 3.3 (parâmetros dos programas) contra os dados: '
                + ('IGUAIS' if not dif else 'DIFERENTES; mande esta saída'))


# ==============================================================================
# 2. O LIMIAR E 3. POR TAMANHO
# ==============================================================================
def sete_completo(dd, b):
    D = dd['D'][b]
    if 3201 not in D or not D[3201]:
        return False
    ps = sorted(D[3201])
    idx = dd['AT5'].ATD.validas(D[3201], ps, TETO_L[3201])
    return len(idx) == N


def _tem_estado(ATD, e, m):
    try:
        ATD.estado(e, m)
        return True
    except KeyError:
        return False


def cruzamento_par(AT5, Db, La, Lb):
    """O cruzamento do território entre La e Lb, na grade comum, como em analise_testes_degraus.colchete,
    com os tetos das estimativas (3000 até 401, 6000 em 801, 12 000 em 1601, 24 000 em 3201). Ficam de fora
    os p em que um dos tamanhos não tem o estado nesse teto (rodada com teto maior e sem marcos); devolve
    (cruzamento, p deixados de fora)."""
    ATD, F = AT5.ATD, AT5.F
    com, fora, ia_, ib_ = _par_base(ATD, Db, La, Lb)
    cz = F.cruzamento(com, ATD.terr(Db[La], com, ia_, TETO_L[La]), ATD.terr(Db[Lb], com, ib_, TETO_L[Lb]))
    return cz, fora


def _par_base(ATD, Db, La, Lb):
    """A grade comum do par (sem os p em que um dos tamanhos não tem o estado no teto da estimativa) e as
    realizações válidas de cada tamanho nela."""
    gr = {L: ATD.grade(Db, L) for L in (La, Lb)}
    com = [p for p in sorted(Db[Lb]) if p in Db[La]] if Lb > 401 else [p for p in gr[Lb] if p in gr[La]]
    fora = [p for p in com if not (_tem_estado(ATD, Db[La][p], TETO_L[La]) and _tem_estado(ATD, Db[Lb][p], TETO_L[Lb]))]
    com = [p for p in com if p not in fora]
    return com, fora, ATD.validas(Db[La], com, TETO_L[La]), ATD.validas(Db[Lb], com, TETO_L[Lb])


def banda_par(AT5, Db, La, Lb, rng):
    """Banda de 68% do cruzamento (La, Lb): as sementes de cada tamanho reamostradas à parte, como em
    analise_testes_degraus.colchete."""
    ATD, F = AT5.ATD, AT5.F
    com, _, ia_, ib_ = _par_base(ATD, Db, La, Lb)
    v = [F.cruzamento(com, ATD.terr(Db[La], com, rng.choice(ia_, len(ia_)), TETO_L[La]),
                      ATD.terr(Db[Lb], com, rng.choice(ib_, len(ib_)), TETO_L[Lb])) for _ in range(ATD.N_BOOT)]
    return F.banda(v)


def banda_meia(AT5, Db, L, rng):
    """Banda de 68% da meia altura p_1/2(L), na grade e com o teto das estimativas."""
    ATD, F = AT5.ATD, AT5.F
    gr = ATD.grade(Db, L)
    idx = ATD.validas(Db[L], gr, TETO_L[L])
    return F.banda([ATD.pmeia(Db[L], gr, rng.choice(idx, len(idx)), TETO_L[L]) for _ in range(ATD.N_BOOT)])


def ler_teste6():
    """{(b, L): {p: {s: desfecho}}} das realizações que o motor deixou indecisas, refeitas no Teste 6 (Parte A): 0 ancorou,
    1 alcançou, 2 segue indecisa depois de 100 000 passos."""
    d = {}
    for arq in sorted(glob.glob(os.path.join(PASTA_T6, 'resultados*.jsonl'))):
        for linha in open(arq, encoding='utf-8'):
            if linha.strip():
                r = json.loads(linha)
                if r['parte'] == 'A':
                    d.setdefault((r['b'], r['L']), {}).setdefault(round(r['p'], 4), {})[r['s']] = r['alc']
    return d


def faltam_no_teste6(dd, T6):
    """Quantas das realizações que o motor deixou indecisas nos seis b com sete tamanhos não estão no Teste 6."""
    return sum(int(s) not in T6.get((b, L), {}).get(p, {})
               for b in B_SEIS if b in dd['D'] for L in dd['D'][b] for p, e in dd['D'][b][L].items()
               for s in np.where(e['alc'] == 2)[0])


def cotas(dd, b):
    """p0 por L e a cota (o menor), com as indecisas como não alcance (trav), sem teto só com os desfechos do motor (sem) e
    para qualquer teto, com os do Teste 6 (qq). Como cota_suporte.py e analise_teste5.py; em 'sem', as realizações da Parte
    C do Teste 5 (teto 48 000) substituem as de b = 1,633 em L = 1601."""
    AT5, Db = dd['AT5'], dd['D'][b]
    troca = {}
    for (bb, L, p), regs in dd['C'].items():
        if bb == b and L == 1601:
            troca.setdefault(1601, {})[p] = {s: r['alc'] for s, r in regs.items()}
    por_L, trav, sem, qq = {}, None, None, None
    for L in sorted(Db):
        if not Db[L] or min(AT5.sementes(e) for e in Db[L].values()) < N:
            continue                                           # só tamanhos com as 400 sementes em todo p
        q, nq = AT5.p0_de(Db[L], 'trav')
        q2, _ = AT5.p0_de(Db[L], 'sem', troca.get(L))
        q3, _ = AT5.p0_de(Db[L], 'sem', dd['T6'].get((b, L)))
        por_L[L] = (q, q2, nq, q3)
        if q is not None and (trav is None or q < trav[0] or (q == trav[0] and L > trav[1])):
            trav = (q, L)
        if q2 is not None and (sem is None or q2 < sem[0] or (q2 == sem[0] and L > sem[1])):
            sem = (q2, L)
        if q3 is not None and (qq is None or q3 < qq[0] or (q3 == qq[0] and L > qq[1])):
            qq = (q3, L)
    # indecisas em p0, no tamanho que dá a cota: no teto das estimativas (motor) e depois do Teste 6. As segundas ainda podem
    # alcançar depois de 100 000 passos; se alguma tiver alcançado antes, p0 só vale para o teto das estimativas
    antes = indecisas = None
    if trav is not None:
        a, _ = AT5.ATD.estado(Db[trav[1]][trav[0]], TETO_L[trav[1]])
        assert not (a == 1).any(), (b, trav)
        antes = int((a == 2).sum())
        a = Db[trav[1]][trav[0]]['alc'].copy()
        for s, c in dd['T6'].get((b, trav[1]), {}).get(trav[0], {}).items():
            a[s] = c
        assert not (a == 1).any(), f'b = {b}: o Teste 6 tem alcance em p0 = {trav[0]}'
        indecisas = int((a == 2).sum())
    return dict(por_L=por_L, trav=trav, sem=sem, qq=qq, indecisas_antes=antes, indecisas=indecisas)


def restricao_ativa(F, Ls, y):
    """(ativa, p_livre): refaz o ajuste de F.extrapolar (fig_5_01_03_limiar_dinamico.py) na mesma grade de psi,
    sem a restrição 0 <= p_1/2(inf) <= min_L p_1/2(L), a > 0. Ela está ativa quando o melhor ajuste sem ela a
    viola; p_livre é o termo constante desse ajuste. (None, nan) se falta alguma meia altura."""
    if len(y) < 3 or any(v is None or not np.isfinite(v) for v in y):
        return None, np.nan
    L, y = np.asarray(Ls, float), np.asarray(y, float)
    melhor = (np.inf, np.nan, np.nan)
    for x in F.X_GRADE:
        M = np.column_stack([np.ones_like(L), L ** (-x)])
        (pc, a), *_ = np.linalg.lstsq(M, y, rcond=None)
        r = float(np.sum((M @ [pc, a] - y) ** 2))
        if r < melhor[0]:
            melhor = (r, float(pc), float(a))
    _, pc, a = melhor
    return not (0.0 <= pc <= y.min() and a > 0), pc


def limiar(dd):
    AT5 = dd['AT5']
    F = AT5.F
    out('\n2. O LIMIAR: intervalo sem ajuste [cruzamento do maior par, p0] e estimativa de ponto')
    out('=' * 100)
    res = {}
    fina = F.carregar(F.PASTA)
    for b in dd['bs']:
        if b == 1.70:
            continue
        ct = cotas(dd, b)
        if b in B_SEIS:
            i = B_SEIS.index(b)
            sete = sete_completo(dd, b)
            Ls, cod = (SETE, 610 + i) if sete else (SEIS, 630 + i)
            r = AT5.colchete(b, dd['D'], Ls, codigo=cod)
            pares = list(zip(Ls[:-1], Ls[1:]))
            cz_par, notas = {}, []
            for par in pares:
                cz_par[par], fora = cruzamento_par(AT5, dd['D'][b], *par)
                if fora:
                    notas.append(f'par {par}: sem o estado no teto da estimativa em p = '
                                 + ', '.join(f'{p:g}' for p in fora) + ' (ficam de fora)')
            rng_m, rng_p = AT5.ATD.gerador(b, COD_MEIA + i), AT5.ATD.gerador(b, COD_PAR + i)
            y_banda = {L: banda_meia(AT5, dd['D'][b], L, rng_m) for L in Ls}
            cz_banda = {par: (banda_par(AT5, dd['D'][b], *par, rng_p) if cz_par[par] is not None else (np.nan, np.nan))
                        for par in pares}
            r4 = F.analisar_b(fina[b]) if b in fina else None        # a estimativa de quatro tamanhos (Tabela 5.1 antiga)
            quatro = (r4['pc'], r4['sist'] + r4['estat']) if r4 and not r4.get('sem_invasao') else (np.nan, np.nan)
            res[b] = dict(Ls=Ls, cz=r['cz'], sup=r['sup'], a=r.get('a'), pc=r['pc'], barra=r.get('barra'),
                          estat=r.get('estat'), psi=r['x'], psi_banda=r.get('x_banda'), y=dict(zip(Ls, r['y'])),
                          y_banda=y_banda, cz_par=cz_par, cz_banda=cz_banda, cota=ct, codigo=cod, notas=notas,
                          quatro=quatro)
        else:
            if b not in fina:
                continue
            r = F.analisar_b(fina[b])
            Ls = tuple(r['Ls'])
            res[b] = dict(Ls=Ls, cz=r['inferior']['p'], sup=r['superior']['p'], a=r.get('amp', np.nan), pc=r['pc'],
                          barra=r['sist'] + r['estat'], estat=r['estat'], psi=r['expoente'],
                          psi_banda=(r['expoente_lo'], r['expoente_hi']),
                          y={L: r['meia'][L]['p'] for L in Ls},
                          y_banda={L: (r['meia'][L]['lo'], r['meia'][L]['hi']) for L in Ls},
                          cz_par={(a, c): r['cruz'][(a, c)]['p'] for a, c in zip(Ls[:-1], Ls[1:])},
                          cz_banda={(a, c): (r['cruz'][(a, c)]['lo'], r['cruz'][(a, c)]['hi'])
                                    for a, c in zip(Ls[:-1], Ls[1:])},
                          cota=ct, codigo='Tabela 5.1', notas=[], quatro=(r['pc'], r['sist'] + r['estat']))
    for b, r in res.items():
        r['restricao'] = restricao_ativa(F, r['Ls'], [r['y'].get(L) for L in r['Ls']])
    f4 = lambda v: '   n/d' if v is None or not np.isfinite(v) else f'{v:.4f}'
    rs = lambda r: 'n/d' if r['restricao'][0] is None else ('ativa' if r['restricao'][0] else 'não')
    out(f"  {'b':>6} | {'L máx':>5} | {'cruzamento':>10} | {'p0':>7} | {'qualquer teto':>13} | "
        f"{'extrapolação':>12} | {'restrição':>9} | {'ponto ± barra (estatística)':>30} | {'psi':>5} | código")
    for b, r in res.items():
        tv, qq = r['cota']['trav'], r['cota']['qq']
        out(f"  {b:6.3f} | {max(r['Ls']):5d} | {f4(r['cz']):>10} | {f4(tv[0] if tv else None):>7} | "
            f"{f4(qq[0] if qq else None):>13} | {f4(r['sup']):>12} | {rs(r):>9} | {f4(r['pc']):>9} ± "
            f"{f4(r['barra'])} ({f4(r['estat'])}) | {r['psi']:5.2f} | {r['codigo']}")
    out('  restrição: ativa quando o melhor ajuste na mesma grade de psi, sem a restrição 0 <= p_1/2(inf) <='
        ' min_L p_1/2(L) e a > 0, a viola; a extrapolação fica então no limite permitido.')
    for b, r in res.items():
        if r['restricao'][0]:
            Lm = min(r['Ls'], key=lambda L: r['y'][L])
            out(f"  restrição ativa em b = {b:g}: sem ela, o ajuste poria p_1/2(inf) em {r['restricao'][1]:.4f}, acima"
                f" da menor meia altura, {r['y'][Lm]:.4f} (L = {Lm}); a extrapolação fica em {r['sup']:.4f}")
    out('  p0: primeiro p da grade a partir do qual nenhuma das 400 realizações alcança, nele e acima (indecisas'
        ' = travadas); qualquer teto: nem alcança nem segue indecisa, com os desfechos do Teste 6. Ali, P_alc <='
        ' 1 - 0,05^(1/400) = 0,0075 (95%). Só entram tamanhos com as 400 sementes em todos os pontos.')
    out('  indecisas em p0, das 400, no tamanho que dá a cota, no teto das estimativas -> depois do Teste 6: ' + '; '.join(
        f"{b:g}: {r['cota']['indecisas_antes']} -> {r['cota']['indecisas']} (L = {r['cota']['trav'][1]})"
        for b, r in res.items() if r['cota']['trav']))
    out('  a cota sem teto, só com o motor -> para qualquer teto, com o Teste 6: ' + '; '.join(
        f"{b:g}: {f4(r['cota']['sem'][0])} (L = {r['cota']['sem'][1]}) -> {f4(r['cota']['qq'][0])} (L = {r['cota']['qq'][1]})"
        for b, r in res.items() if r['cota']['sem'] and r['cota']['qq']))
    out(f'  p_c - p0 (1,07): {f4(P_C - res[1.07]["cota"]["trav"][0]) if 1.07 in res and res[1.07]["cota"]["trav"] else "n/d"}')
    out('\n3. POR TAMANHO: meia altura p_1/2(L) e cruzamento de cada par consecutivo, com a banda de 68%')
    out('=' * 100)
    fb = lambda v, bd: f'{f4(v)} [{f4(bd[0])}, {f4(bd[1])}]'
    for b, r in res.items():
        out(f"  b = {b}: p_1/2: " + ', '.join(f'{L}: {fb(v, r["y_banda"][L])}' for L, v in r['y'].items()))
        out(f"           cruzamentos: " + ', '.join(f'({a}, {c}): {fb(v, r["cz_banda"][(a, c)])}'
                                                   for (a, c), v in r['cz_par'].items()))
        out(f"           p0 por L (travadas / sem teto, só com o motor / qualquer teto): " + ', '.join(
            f'{L}: {f4(v[0])}/{f4(v[1])}/{f4(v[3])}' for L, v in r['cota']['por_L'].items()))
        lo, hi = r['psi_banda'] if r.get('psi_banda') is not None else (np.nan, np.nan)
        out(f"           psi = {r['psi']:.3f} (banda de 68%: {f4(lo)} a {f4(hi)}); "
            f"com L <= 401: {f4(r['quatro'][0])} ± {f4(r['quatro'][1])}")
        for nota in r['notas']:
            out(f'           nota: {nota}')
    out('\n4. OS DEGRAUS: estimativas de ponto (regra 4G do Teste 4, só em 4/3 e 3/2: resolvido se a diferença passa')
    out('   da soma das barras; nos outros, descritivo) e folga entre os intervalos sem ajuste (positiva: separados;')
    out('   negativa: menos a sobreposição), com a cota p0 e com a cota para qualquer teto')
    out('=' * 100)
    for d in degraus(res):
        ver = ('resolvido' if d['dif'] > d['soma'] else 'não resolvido') if d['nome'] in REGRA_4G else 'descritivo'
        out(f"  {d['nome']}: b = {d['b1']} e {d['b2']}: diferença {d['dif']:.5f} contra soma das barras "
            f"{d['soma']:.5f} -> {ver}; folga dos intervalos {d['folga']:+.4f} "
            f"({'SEPARADOS' if d['folga'] > 0 else 'sobrepostos'}); qualquer teto {d['folga_qq']:+.4f} "
            f"({'SEPARADOS' if d['folga_qq'] > 0 else 'sobrepostos'})")
    return res


def degraus(res):
    """Para cada degrau de DEGRAUS com os dois lados em res: diferença das estimativas de ponto, soma das
    barras e a folga entre os intervalos sem ajuste [cruzamento, p0], com a cota p0 e com a de qualquer teto."""
    lista = []
    for nome, b1, b2 in DEGRAUS:
        if b1 not in res or b2 not in res:
            continue
        r1, r2 = res[b1], res[b2]
        folgas = []
        for conv in ('trav', 'qq'):
            p1, p2 = r1['cota'][conv], r2['cota'][conv]
            # [a1, b1] e [a2, b2]: max(a1, a2) - min(b1, b2) é a distância entre os intervalos quando se separam
            # e menos a sobreposição quando se sobrepõem (antes: max(a1 - b2, a2 - b1), que difere se um contém
            # o outro)
            folgas.append(max(r1['cz'], r2['cz']) - min(p1[0], p2[0]) if p1 and p2 else np.nan)
        lista.append(dict(nome=nome, b1=b1, b2=b2, dif=abs(r1['pc'] - r2['pc']), soma=r1['barra'] + r2['barra'],
                          folga=folgas[0], folga_qq=folgas[1]))
    return lista


def _cel(v, casas=None):
    """Célula numérica; '---' fora do modo matemático quando não há valor."""
    s = num(v, casas)
    return '---' if s == '---' else f'${s}$'


def tex_limiar(res):
    """Os corpos das três tabelas do limiar do Capítulo 5; devolve {nome: [linhas]}, que também vão para
    tabelas_limiar.tex entre as marcas que o Capítulo 5 usa."""
    blocos = {}
    # 1. a tabela final: b, intervalo k/m, L máximo, cruzamento, p0, indecisas em p0 (depois do Teste 6), extrapolação,
    #    estimativa de ponto e a de quatro tamanhos (L de 51 a 401; nos b só com esses tamanhos, as duas coincidem).
    #    A cota para qualquer teto só difere de p0 onde sobram indecisas, e a legenda a dá
    linhas = []
    for b in B_TODOS:
        if b == 1.70:
            linhas.append(f"        ${bnum(b)}$ & {INTERVALO_KM[b]} & $801$ & --- & --- & --- & --- & --- & --- \\\\")
            continue
        if b not in res:
            continue
        r = res[b]
        casas = 3 if max(r['Ls']) == 401 else 4
        tv = r['cota']['trav']
        q = r['quatro']
        linhas.append(f"        ${bnum(b)}$ & {INTERVALO_KM[b]} & ${max(r['Ls'])}$ & {_cel(r['cz'], casas)} & "
                      f"{_cel(tv[0] if tv else None)} & ${r['cota']['indecisas']}$ & {_cel(r['sup'], casas)} & "
                      f"${num(r['pc'], casas)} \\pm {num(r['barra'], casas)}$ & "
                      f"${num(q[0], 3)} \\pm {num(q[1], 3)}$ \\\\")
    blocos['limiar'] = linhas
    # 2. por tamanho, nos b com os sete (ou seis) tamanhos: em cada b, uma linha com a meia altura de cada L (e o
    #    expoente da extrapolação) e outra com o cruzamento de cada L com o tamanho anterior
    seis = [b for b in B_SEIS if b in res]
    if seis:
        Ls = max((res[b]['Ls'] for b in seis), key=len)
        l1 = []
        for k, b in enumerate(seis):
            r = res[b]
            lo, hi = r['psi_banda'] if r.get('psi_banda') is not None else (np.nan, np.nan)
            psi = (f"${num(r['psi'], 2)}^{{+{num(hi - r['psi'], 2)}}}_{{-{num(r['psi'] - lo, 2)}}}$"
                   if np.isfinite(lo) and np.isfinite(hi) else _cel(r['psi'], 2))
            if k:
                l1.append(r'        \addlinespace')
            l1.append(f"        ${bnum(b)}$ & meia altura & " + ' & '.join(_cel(r['y'].get(L), 4) for L in Ls)
                      + f" & {psi} \\\\")
            cz = [_cel(r['cz_par'].get((La, Lb)), 4) for La, Lb in zip(Ls[:-1], Ls[1:])]
            l1.append("         & cruzamento & --- & " + ' & '.join(cz) + r' & \\')
        blocos['tamanho'] = l1
    # 3. os degraus. A folga é uma coluna só enquanto for a mesma com a cota p0 e com a de qualquer teto, como diz a legenda
    l3 = []
    for d in degraus(res):
        if abs(d['folga'] - d['folga_qq']) > 1e-9:
            out(f"  [ATENÇÃO] {d['nome']}: a folga muda com a cota para qualquer teto; a legenda da tabela diz que não muda")
        l3.append(f"        ${d['nome']}$ & ${bnum(d['b1'])}$ e ${bnum(d['b2'])}$ & ${num(d['dif'], 4)}$ & "
                  f"${num(d['soma'], 4)}$ & ${sinal(d['folga'])}$ \\\\")
    blocos['degraus'] = l3
    for nome in BLOCOS:
        if nome in blocos:
            tex.write(f'% INÍCIO: gerado por tabelas_limiar.py ({nome})\n' + '\n'.join(blocos[nome])
                      + f'\n% FIM: gerado por tabelas_limiar.py ({nome})\n\n')
    return blocos


def sinal(v):
    """+0,0059 e -0,0134, com o sinal de menos do modo matemático."""
    return ('+' if v >= 0 else '-') + num(abs(v), 4)


def gravar_json(res):
    """Os números das tabelas, para as Figuras 5.2 e 5.3 (que não refazem nenhuma conta)."""
    def f(v):
        return None if v is None or not np.isfinite(float(v)) else float(v)
    d = {}
    for b, r in res.items():
        tv, sm, qq = r['cota']['trav'], r['cota']['sem'], r['cota']['qq']
        d[f'{b:g}'] = dict(
            Ls=list(r['Ls']), cruzamento_final=f(r['cz']), extrapolacao=f(r['sup']), amplitude=f(r.get('a')),
            psi=f(r['psi']), psi_banda=[f(x) for x in (r.get('psi_banda') or (None, None))],
            ponto=f(r['pc']), barra=f(r['barra']), estatistica=f(r['estat']),
            quatro_tamanhos=[f(x) for x in r['quatro']],
            # cota_sem_teto: só com o motor, como publicada até a v1.3 (analise_teste6.py a lê como "antes")
            cota=f(tv[0]) if tv else None, cota_sem_teto=f(sm[0]) if sm else None,
            cota_qualquer_teto=f(qq[0]) if qq else None, indecisas_em_p0=r['cota']['indecisas'],
            meia_altura={str(L): f(v) for L, v in r['y'].items()},
            meia_altura_banda={str(L): [f(x) for x in v] for L, v in r['y_banda'].items()},
            cruzamento={f'{a}-{c}': f(v) for (a, c), v in r['cz_par'].items()},
            cruzamento_banda={f'{a}-{c}': [f(x) for x in v] for (a, c), v in r['cz_banda'].items()},
            p0={str(L): [f(v[0]), f(v[1])] for L, v in r['cota']['por_L'].items()},
            p0_qualquer_teto={str(L): f(v[3]) for L, v in r['cota']['por_L'].items()},
            codigo=str(r['codigo']))
    arq = os.path.join(VERIF, 'tabelas_limiar.json')
    json.dump(dict(gerado_por='tabelas_limiar.py', p_c=P_C, b=d), open(arq, 'w', encoding='utf-8'),
              indent=1, ensure_ascii=False)
    return arq


def robustez(res, F):
    """6. Robustez da extrapolação (descritivo: não muda nenhuma tabela, nem o JSON). Nos seis b com sete tamanhos:
    a extrapolação de eq:extrapolacao com os sete tamanhos (a da Tabela 5.1) e a mesma sem L = 51; a forma
    p_inf + c/ln L, ajustada por mínimos quadrados, sem pesos, às meias alturas dos quatro maiores tamanhos, com o
    maior resíduo; e a queda da meia altura na última duplicação de L contra a distância que ainda falta dela até
    a extrapolação. Nenhuma das duas formas é dada como a certa: a seção mede quanto o limite depende da forma."""
    out('\n6. ROBUSTEZ DA EXTRAPOLAÇÃO (descritivo; não entra em nenhuma estimativa)')
    out('=' * 100)
    out(f"  {'b':>6} | {'p½(1601)':>8} {'p½(3201)':>8} {'queda':>7} | {'extrap.':>7} {'falta':>7} | "
        f"{'sem L=51':>8} | {'1/ln L':>7} {'resíduo':>8} | {'cruzam.':>7}")
    for b in B_SEIS:
        r = res.get(b)
        if r is None or max(r['Ls']) < 3201:
            continue
        Ls = list(r['Ls'])
        y = np.array([r['y'][L] for L in Ls], float)
        sem51 = F.extrapolar(Ls[1:], list(y[1:]))[0]
        x = 1.0 / np.log(np.array(Ls[-4:], float))
        A = np.vstack([np.ones_like(x), x]).T
        coef = np.linalg.lstsq(A, y[-4:], rcond=None)[0]
        resid = float(np.max(np.abs(A @ coef - y[-4:])))
        out(f"  {b:6.3f} | {y[-2]:8.4f} {y[-1]:8.4f} {y[-2] - y[-1]:7.4f} | {r['sup']:7.4f} {y[-1] - r['sup']:7.4f} | "
            f"{sem51:8.4f} | {coef[0]:7.4f} {resid:8.4f} | {r['cz']:7.4f}")
    out('  queda: p½(1601) - p½(3201); falta: p½(3201) - extrapolação; 1/ln L: o limite p_inf da forma p_inf + c/ln L')
    out('  nos quatro maiores tamanhos (401 a 3201); resíduo: o maior |p½(L) - ajuste| nesses quatro.')


def conferir_texto(blocos):
    """Compara os blocos gerados com os do Capítulo 5 (linhas sem espaços nas pontas; linhas vazias ignoradas)."""
    out('\n5. AS TABELAS DO LIMIAR NO CAPÍTULO 5 CONTRA AS GERADAS AGORA')
    out('=' * 100)
    if not os.path.exists(CAP5):
        out(f'  [sem {os.path.relpath(CAP5, AQUI)}: nada a conferir]')
        return
    texto = open(CAP5, encoding='utf-8').read()
    for nome in BLOCOS:
        ini, fim = f'% INÍCIO: gerado por tabelas_limiar.py ({nome})', f'% FIM: gerado por tabelas_limiar.py ({nome})'
        if ini not in texto or fim not in texto:
            out(f'  {nome}: AUSENTE no Capítulo 5')
            continue
        trecho = texto.split(ini, 1)[1].split(fim, 1)[0]
        no_texto = [s.strip() for s in trecho.splitlines() if s.strip()]
        gerado = [s.strip() for s in blocos.get(nome, []) if s.strip()]
        out(f'  {nome}: ' + ('IGUAL' if no_texto == gerado else 'DIFERENTE (o bloco certo está em tabelas_limiar.tex)'))


def main():
    os.makedirs(VERIF, exist_ok=True)
    so_exp = '--experimentos' in sys.argv or '--conferir' in sys.argv
    tabela_grades(conferir='--conferir' in sys.argv)
    if not so_exp:
        dd = carregar_dados()
        if dd is None:
            out('\n[sem dados: as tabelas do limiar precisam dos arquivos de dados]')
        else:
            dd['T6'] = ler_teste6()
            falta = faltam_no_teste6(dd, dd['T6'])
            if falta:
                sys.exit(f'\nFaltam {falta} das realizações que o motor deixou indecisas em {os.path.basename(PASTA_T6)}/'
                         'resultados.jsonl (o arquivo está vazio ou incompleto?). Nada foi gravado.')
            res = limiar(dd)
            blocos = tex_limiar(res)
            out(f'\n[gravado] {os.path.relpath(gravar_json(res), AQUI)}')
            conferir_texto(blocos)
            robustez(res, dd['AT5'].F)
    sufixo = '_experimentos' if so_exp else ''
    open(os.path.join(VERIF, f'tabelas_limiar{sufixo}.txt'), 'w', encoding='utf-8').write(buf.getvalue())
    open(os.path.join(VERIF, f'tabelas_limiar{sufixo}.tex'), 'w', encoding='utf-8').write(tex.getvalue())
    print(f"\n[gravado] resultados_verificacao/tabelas_limiar{sufixo}.txt e .tex")


if __name__ == '__main__':
    main()
