"""
Os tamanhos de rede são independentes entre si? (Seções 3.1 e 3.6 e Eq. 3.6; regra fixada antes em
PREREGISTRO_independencia_tamanhos.md.)

    python verif_independencia_tamanhos.py      # cerca de um minuto; não simula a dinâmica

A realização s usa a semente 2000 + s em todos os tamanhos. Em cada tamanho, os buracos são os
primeiros N_h sítios de uma ordem aleatória dos L^2 sítios, e a ordem muda com L; o texto trata os
tamanhos como amostras independentes (o bootstrap reamostra cada tamanho por conta própria, e a
Eq. 3.6 soma as meias larguras em quadratura). Este programa confere isso em duas partes.

Parte 1, o substrato (não lê dados). Gera os substratos com as mesmas chamadas da varredura
(np.random.seed e engine_v2.inicializar_universo), sementes 2000 a 2399, p = 0,36, nos pares de
tamanhos vizinhos de 51 a 801, e mede:
  - a coincidência por índice: a fração dos buracos de L que também são buracos de L' no mesmo índice
    do sorteio (o acaso dá p);
  - a coincidência por posição: o mesmo, na mesma posição em relação ao centro;
  - a correlação, entre as sementes, da fração de buracos em blocos centrais de 9, 25 e 51 sítios
    de lado, em volta da colônia.

Parte 2, os desfechos (lê os JSON de limiar_dinamico_v3_moore1_eps1e-05_n09/). Para cada b e cada par
de tamanhos vizinhos (51 e 101, 101 e 201, 201 e 401), nos valores de p comuns:
  - phi: a correlação entre alcançou (1) e não alcançou (0, indecisas incluídas) da mesma semente nos
    dois tamanhos, nas células em que P_alc fica entre 0,1 e 0,9 nos dois;
  - r_T: a correlação entre os territórios finais da mesma semente nos dois tamanhos, em todas as
    células.
O nulo vem de 1000 permutações das sementes do tamanho maior (a mesma permutação em todos os p de
um b, o que preserva o aninhamento).

Regra (do pré-registro): a independência é aceita na prática se a média geral e a de cada par de
tamanhos ficam em |phi| <= 0,05 e |r_T| <= 0,05. Se alguma passar disso, o texto não diz que os
tamanhos são independentes antes de as bandas serem refeitas com reamostragem conjunta das sementes
entre tamanhos e comparadas com as publicadas.

Grava o que imprime em resultados_verificacao/verif_independencia_tamanhos.txt.
"""
import glob
import io
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
PASTA = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')
SAIDA = os.path.join(AQUI, 'resultados_verificacao', 'verif_independencia_tamanhos.txt')
SEMENTES = range(2000, 2400)
PARES_SUBSTRATO = [(51, 101), (101, 201), (201, 401), (401, 801)]
P_SUBSTRATO = 0.36
BLOCOS = (9, 25, 51)
PARES_DESFECHO = [(51, 101), (101, 201), (201, 401)]
FAIXA_ALC = (0.1, 0.9)
N_PERM = 1000
TOLERANCIA = 0.05

buf = io.StringIO()


def out(s=''):
    print(s)
    buf.write(s + '\n')


# ==============================================================================
# PARTE 1 — O SUBSTRATO
# ==============================================================================
def substratos():
    import varredura_limiar_dinamico as V
    V.configurar_motor(1.07)
    motor = V.motor

    def buracos(L, s):
        np.random.seed(s)
        grid, _, _, origem = motor.inicializar_universo(L, p_buracos=P_SUBSTRATO, p_coop=0.0)
        return grid == motor.INDICE_BURACO, origem

    out('PARTE 1 — o substrato: a mesma semente em dois tamanhos vizinhos '
        f'(sementes {SEMENTES[0]} a {SEMENTES[-1]}, p = {P_SUBSTRATO})')
    out(f'  acaso: {P_SUBSTRATO:.2f} nas duas coincidências; '
        f'erro-padrão de uma correlação com {len(SEMENTES)} sementes: {1 / np.sqrt(len(SEMENTES)):.3f}')
    for L1, L2 in PARES_SUBSTRATO:
        por_indice, por_posicao = [], []
        blocos = {n: ([], []) for n in BLOCOS if n <= L1}
        for s in SEMENTES:
            h1, o1 = buracos(L1, s)
            h2, o2 = buracos(L2, s)
            por_indice.append(h2.ravel()[:L1 * L1][h1.ravel()].mean())
            # mesma posição em relação ao centro (a origem da colônia)
            dr, dc = o2[0] - o1[0], o2[1] - o1[1]
            por_posicao.append(h2[dr:dr + L1, dc:dc + L1][h1].mean())
            for n, (a, b) in blocos.items():
                r = n // 2
                a.append(h1[o1[0] - r:o1[0] + r + 1, o1[1] - r:o1[1] + r + 1].mean())
                b.append(h2[o2[0] - r:o2[0] + r + 1, o2[1] - r:o2[1] + r + 1].mean())
        rs = '; '.join(f'bloco {n}: {np.corrcoef(a, b)[0, 1]:+.3f}' for n, (a, b) in blocos.items())
        out(f'  L = {L1:4d} e {L2:4d}: coincidência por índice {np.mean(por_indice):.3f}, '
            f'por posição {np.mean(por_posicao):.3f}; correlação da fração de buracos, {rs}')


# ==============================================================================
# PARTE 2 — OS DESFECHOS
# ==============================================================================
def carregar():
    dados = {}
    for arq in sorted(glob.glob(os.path.join(PASTA, 'resultados_b*.json'))):
        b = float(os.path.basename(arq).split('_b')[1][:-5])
        d = json.load(open(arq, encoding='utf-8'))
        dados[b] = {(e['L'], round(e['p'], 4)): (np.array(e['alc']), np.array(e['frac']))
                    for k, e in d.items() if not k.startswith('_')}
    return dados


def corr(x, y):
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def celulas(dados, L1, L2):
    """Para cada b, as células (p) comuns aos dois tamanhos: (alc1, alc2, terr1, terr2), mesmo n."""
    por_b = {}
    for b, D in dados.items():
        ps = sorted({p for (L, p) in D if L == L1} & {p for (L, p) in D if L == L2})
        cs = []
        for p in ps:
            a1, t1 = D[(L1, p)]
            a2, t2 = D[(L2, p)]
            n = min(len(a1), len(a2))
            cs.append(((a1[:n] == 1).astype(float), (a2[:n] == 1).astype(float), t1[:n], t2[:n]))
        if cs:
            por_b[b] = cs
    return por_b


def medias(por_b, perm=None):
    """Médias de phi (células de transição) e de r_T (todas), com as sementes de L2 permutadas."""
    phis, rts = [], []
    for b, cs in por_b.items():
        for a1, a2, t1, t2 in cs:
            # a mesma permutação em todos os p de um b; numa célula com menos sementes, só os índices dela
            j = np.arange(len(a2)) if perm is None else perm[b][perm[b] < len(a2)]
            if FAIXA_ALC[0] <= a1.mean() <= FAIXA_ALC[1] and FAIXA_ALC[0] <= a2.mean() <= FAIXA_ALC[1]:
                v = corr(a1, a2[j])
                if np.isfinite(v):
                    phis.append(v)
            v = corr(t1, t2[j])
            if np.isfinite(v):
                rts.append(v)
    return phis, rts


def desfechos():
    out()
    out('PARTE 2 — os desfechos da mesma semente em tamanhos vizinhos (varredura fina, indecisas = não alcance)')
    if not os.path.isdir(PASTA):
        out(f'  [sem dados] não achei {os.path.basename(PASTA)}/ ao lado deste programa')
        return None
    dados = carregar()
    rng = np.random.default_rng(11)
    veredito = True
    todos_phi, todos_rt, todos_null_phi, todos_null_rt = [], [], [], []
    for L1, L2 in PARES_DESFECHO:
        por_b = celulas(dados, L1, L2)
        phis, rts = medias(por_b)
        nulos = []
        for _ in range(N_PERM):
            perm = {b: rng.permutation(max(len(c[1]) for c in cs)) for b, cs in por_b.items()}
            f, r = medias(por_b, perm)
            nulos.append((np.mean(f) if f else np.nan, np.mean(r) if r else np.nan))
        nulos = np.array(nulos)
        mf, mr = (np.mean(phis) if phis else np.nan), (np.mean(rts) if rts else np.nan)
        zf = (mf - np.nanmean(nulos[:, 0])) / np.nanstd(nulos[:, 0]) if phis else np.nan
        zr = (mr - np.nanmean(nulos[:, 1])) / np.nanstd(nulos[:, 1]) if rts else np.nan
        ok = (not phis or abs(mf) <= TOLERANCIA) and (not rts or abs(mr) <= TOLERANCIA)
        veredito &= ok
        out(f'  L = {L1:3d} e {L2:3d}: phi médio {mf:+.3f} em {len(phis)} células de transição '
            f'(nulo {np.nanmean(nulos[:, 0]):+.3f} ± {np.nanstd(nulos[:, 0]):.3f}, z = {zf:+.1f}); '
            f'r_T médio {mr:+.3f} em {len(rts)} células (nulo {np.nanmean(nulos[:, 1]):+.3f} '
            f'± {np.nanstd(nulos[:, 1]):.3f}, z = {zr:+.1f}) -> {"dentro" if ok else "FORA"} de ±{TOLERANCIA}')
        todos_phi += phis
        todos_rt += rts
    mf, mr = np.mean(todos_phi), np.mean(todos_rt)
    ok = abs(mf) <= TOLERANCIA and abs(mr) <= TOLERANCIA
    veredito &= ok
    out(f'  todos os pares: phi médio {mf:+.3f} ({len(todos_phi)} células); r_T médio {mr:+.3f} '
        f'({len(todos_rt)} células)')
    return veredito


if __name__ == '__main__':
    out('=' * 100)
    out('INDEPENDÊNCIA ENTRE TAMANHOS DE REDE (regra em PREREGISTRO_independencia_tamanhos.md)')
    out('=' * 100)
    substratos()
    v = desfechos()
    out()
    if v is None:
        out('VEREDITO: sem os dados da varredura, só a parte 1')
    elif v:
        out(f'VEREDITO: ACEITA — todas as médias em |phi| e |r_T| <= {TOLERANCIA}; os tamanhos podem ser '
            'tratados como independentes')
    else:
        out(f'VEREDITO: NÃO ACEITA — alguma média passa de {TOLERANCIA}; refazer as bandas com reamostragem '
            'conjunta das sementes entre tamanhos antes de afirmar a independência')
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    open(SAIDA, 'w', encoding='utf-8').write(buf.getvalue())
    print(f'\n(gravado em {SAIDA})')
