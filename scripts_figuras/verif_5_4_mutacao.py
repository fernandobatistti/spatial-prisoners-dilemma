"""
Seção 5.4 e Apêndice B ("Núcleos mínimos") — conferências sobre o experimento de mutação.

    python verif_5_4_mutacao.py                 # só lê os dados (segundos)
    python verif_5_4_mutacao.py --diagnostico   # + reconstrói um evento de nucleação (~1 min;
                                                #   precisa de engine_v2.py e do Numba)

Lê os JSON do experimento de mutação (mutacao_v1_moore1_eps1e-05_n09/resultados_b*_mu*.json,
gravados por varredura_mutacao.py). Não altera nada.

O que imprime
-------------
(1) O horizonte de cada realização, por taxa: T_max = min(t_teto, max(1000, k_tempo/mu)),
    com k_tempo e t_teto lidos do registro de parâmetros dos próprios arquivos, e a regra de
    parada t_esc + t_pos. É o horizonte que entra nas contas do Apêndice B.
(2) Nucleação espontânea: em cada célula (b, mu, L, p), quantas realizações registraram um
    aglomerado de cooperadores viável (>= s_nucleo sítios) fora da colônia, e em que instante.
    Instantes idênticos em células diferentes vêm da mesma semente: o gerador de mutações é o
    mesmo em todo (b, p), e os buracos são aninhados em p.
(3) Estacionariedade nas células citadas na Seção 5.4.3 (b = 1,07, p = 0,42, L = 101): a
    densidade média de cooperadores nos 20 % finais da série (rho_est) e nos 20 % anteriores
    (rho_ant), o erro-padrão, o critério de varredura_mutacao.resumir
    (|rho_est - rho_ant| <= 2 erro + 0,01), a fração de percolação na janela final e a duração
    das séries.
(4) Com --diagnostico: refaz a primeira nucleação registrada em mu = 1e-3, L = 201 e descreve o
    aglomerado (tamanho, sítios ativos e buracos na vizinhança, vizinhos desertores).

Saída: imprime e grava resultados_verificacao/verif_5_4_mutacao.txt.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'mutacao_v1_moore1_eps1e-05_n09')
SAIDA = os.path.join(AQUI, 'resultados_verificacao')
DIAG = '--diagnostico' in sys.argv
linhas = []


def out(s=''):
    print(s, flush=True)
    linhas.append(s)


def carregar():
    dados, meta = {}, None
    for arq in sorted(glob.glob(os.path.join(PASTA, 'resultados_b*_mu*.json'))):
        d = json.load(open(arq))
        meta = meta or d.get('_meta')
        for k, e in d.items():
            if not k.startswith('_'):
                dados[(round(e['b'], 4), e['mu'], e['L'], round(e['p'], 4))] = e
    if not dados:
        sys.exit(f'[ERRO] nenhum resultados_b*_mu*.json em {PASTA}')
    return dados, meta


def horizonte(mu, meta):
    return int(min(meta['t_teto'], max(1000, meta['k_tempo'] / mu)))


def main():
    dados, meta = carregar()
    mus = sorted({k[1] for k in dados})
    out('=' * 96)
    out('EXPERIMENTO DE MUTAÇÃO — horizontes, nucleação e estacionariedade')
    out('=' * 96)

    out('(1) horizonte por taxa (k_tempo = %g, t_teto = %d, t_pos = %d, s_nucleo = %d):'
        % (meta['k_tempo'], meta['t_teto'], meta['t_pos'], meta['s_nucleo']))
    for mu in mus:
        out(f'    mu = {mu:<6g}  T_max = {horizonte(mu, meta):>6d} passos '
            f'(a realização para antes se escapar: em t_esc + {meta["t_pos"]})')

    out('')
    out('(2) realizações com nucleação espontânea, por célula (n_nucleou / n; instantes)')
    for mu in mus:
        for L in sorted({k[2] for k in dados}):
            tot = nuc = 0
            celulas = []
            for k in sorted(dados):
                if k[1] != mu or k[2] != L:
                    continue
                tn = np.array(dados[k]['t_nuc'], float)
                tot += len(tn)
                nuc += int((tn > 0).sum())
                if (tn > 0).any():
                    celulas.append(f'b={k[0]:g} p={k[3]:.2f}: {int((tn > 0).sum())}/{len(tn)} '
                                   f'(t = {", ".join(str(int(x)) for x in sorted(tn[tn > 0])[:4])}'
                                   f'{", ..." if (tn > 0).sum() > 4 else ""})')
            out(f'  mu = {mu:<6g} L = {L}: {nuc} de {tot} realizações nuclearam')
            if mu <= 3e-3:
                for c in celulas:
                    out(f'        {c}')
    # mesmo instante em células diferentes
    por_t = defaultdict(list)
    for k, e in dados.items():
        for s, t in enumerate(e['t_nuc']):
            if t > 0 and k[1] == 1e-3:
                por_t[(k[2], s, int(t))].append(k)
    rep = {kk: v for kk, v in por_t.items() if len(v) > 1}
    if rep:
        out('  em mu = 1e-3, instantes de nucleação repetidos em células diferentes (mesma semente):')
        for (L, s, t), ks in sorted(rep.items()):
            out(f'        L = {L}, semente índice {s} (semente {meta["semente_base"] + s}), t = {t}: '
                + '; '.join(f'b={k[0]:g} p={k[3]:.2f}' for k in sorted(ks)))

    out('')
    out('(3) estacionariedade em b = 1,07, p = 0,42, L = 101 (as células da Seção 5.4.3)')
    out(f"  {'mu':>7} | {'rho_ant':>7} {'rho_est':>7} {'erro':>6} {'critério':>9} | {'perc':>5} | "
        f"{'t_esc med':>9} {'t_fim med':>9} {'t_fim max':>9}")
    for mu in mus:
        e = dados.get((1.07, mu, 101, 0.42))
        if not e:
            continue
        re_, ra = np.array(e['rho_est'], float), np.array(e['rho_ant'], float)
        err = np.nanstd(re_, ddof=1) / np.sqrt(len(re_))
        estac = abs(np.nanmean(re_) - np.nanmean(ra)) <= 2 * max(err, 1e-9) + 0.01
        te, tf = np.array(e['t_esc'], float), np.array(e['t_fim'], float)
        out(f'  {mu:>7g} | {np.nanmean(ra):7.3f} {np.nanmean(re_):7.3f} {err:6.3f} '
            f'{"estac." if estac else "NÃO":>9} | {np.nanmean(e["perc"]):5.2f} | '
            f'{np.median(te[te > 0]) if (te > 0).any() else np.nan:9.0f} {np.median(tf):9.0f} {tf.max():9.0f}')
    out('  rho_ant: 60-80 % da série; rho_est: 80-100 %; perc: fração de amostras da janela final em')
    out('  que algum aglomerado de cooperadores dá a volta no toro.')

    if DIAG:
        diagnostico(dados, meta)
    out('=' * 96)
    os.makedirs(SAIDA, exist_ok=True)
    with open(os.path.join(SAIDA, 'verif_5_4_mutacao.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f'\n  -> {os.path.join(SAIDA, "verif_5_4_mutacao.txt")}')


def diagnostico(dados, meta):
    """Refaz, com o motor, a primeira nucleação registrada em mu = 1e-3 e L = 201."""
    sys.path.insert(0, AQUI)
    import engine_v2 as M
    cands = sorted((int(t), k, s) for k, e in dados.items() if k[1] == 1e-3 and k[2] == 201
                   for s, t in enumerate(e['t_nuc']) if t > 0)
    if not cands:
        out('(4) nenhuma nucleação em mu = 1e-3, L = 201')
        return
    t_alvo, (b, mu, L, p), s = cands[0]
    sem = meta['semente_base'] + s
    out('')
    out(f'(4) diagnóstico: b = {b:g}, p = {p:.2f}, L = {L}, mu = {mu:g}, semente {sem}, '
        f'nucleação registrada em t = {t_alvo}')
    M.TIPO_VIZINHANCA, M.PROFUNDIDADE_VIZINHANCA, M.TOPOLOGIA_TABULEIRO = 'moore', 1, 'toroide'
    M.ESTRATEGIA_MAR, M.ESTRATEGIA_INVASOR = M.INDICE_D, M.INDICE_C
    M.CONFIG_INVASORES = [{'tipo': 'cartesiano', 'x': 0, 'y': 0, 'tamanho': meta['lado_colonia']}]
    M.CONFIG_BURACOS = []
    M.PROPORCAO_RANDOM_COOPERADORES, M.K_FERMI, M.PROBABILIDADE_ATUALIZACAO = 0.0, 0.0, 1.0
    M.EPSILON_P, M.b = meta['epsilon'], b
    dirs = M.gerar_vizinhanca('moore', 1)
    np.random.seed(sem)
    grid, _, col, orig = M.inicializar_universo(L, p_buracos=p, p_coop=0.0)
    ativo, ell, ux, uy = M.construir_substrato(grid, col, orig, L, dirs)
    labels = np.zeros((L, L), np.int32)
    qr, qc = np.zeros(L * L, np.int32), np.zeros(L * L, np.int32)
    ox, oy = np.zeros((L, L), np.int32), np.zeros((L, L), np.int32)
    px, py = np.zeros(L * L + 1, np.bool_), np.zeros(L * L + 1, np.bool_)
    keep = np.zeros(L * L + 1, np.bool_)
    rng = np.random.default_rng(meta['semente_mutacao'] + sem)
    PM = M.matriz_payoff()
    C, D, H = M.INDICE_C, M.INDICE_D, M.INDICE_BURACO
    di, du = np.zeros((1, 1), np.int32), np.zeros((1, 1))
    for t in range(1, t_alvo + 1):
        _, _, pay = M.censo_e_payoff_numba(grid, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], dirs)
        prop = M.escolha_racional_numba(grid, pay, L, 0.0, 0.0, dirs, di, du)
        r = rng.random((L, L))
        mut = ((grid == C) & (r < mu)) | ((grid == D) & (r < mu))
        grid = np.where(mut, (prop + 1) % 2, prop).astype(np.int32)
        grid[~ativo] = H
        eh = grid == C
        nlab = M.rotular_toro(eh, L, dirs, labels, qr, qc, ox, oy, px, py)
        col = M.atualizar_colonia(labels, nlab, col, L, dirs, keep)
    tam = np.bincount(labels.ravel(), minlength=nlab + 1)
    tam[0] = 0
    fora = np.ones(nlab + 1, bool)
    fora[0] = False
    rc = np.unique(labels[col])
    fora[rc[rc > 0]] = False
    if not (fora.any() and tam[fora].max() >= meta['s_nucleo']):
        out('    o aglomerado não foi reproduzido neste instante (verificar)')
        return
    lab = int(np.argmax(np.where(fora, tam, 0)))
    m = labels == lab
    viz = np.zeros((L, L), bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            viz |= np.roll(np.roll(m, dr, 0), dc, 1)
    viz &= ~m
    out(f'    reproduzido: aglomerado de {int(m.sum())} cooperadores fora da colônia, no mesmo '
        f'componente do substrato que ela: {bool((ell >= 0)[m].all())}')
    out(f'    vizinhança imediata do aglomerado ({int(viz.sum())} sítios): '
        f'{int((grid[viz] == H).sum())} buracos, {int((grid[viz] == D).sum())} desertores, '
        f'{int((grid[viz] == C).sum())} cooperadores; fração de buracos {np.mean(grid[viz] == H):.2f} '
        f'(média da rede: {p:.2f})')
    nd = sum(np.roll(np.roll(grid == D, dr, 0), dc, 1) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
             if dr or dc)
    out(f'    vizinhos desertores por cooperador do aglomerado: média {nd[m].mean():.2f}, '
        f'máximo {int(nd[m].max())}')


if __name__ == '__main__':
    main()
