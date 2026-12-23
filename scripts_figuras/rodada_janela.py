"""
rodada_janela.py — a mesma realização de varredura_limiar_dinamico.uma_rodada, calculada só na
janela em volta da colônia. Não é um modelo novo: chama as MESMAS funções Numba de engine_v2.py
(censo_e_payoff_numba e escolha_racional_numba), com o mesmo substrato, as mesmas sementes e os
mesmos testes de parada. Serve para rodar redes grandes (L = 1601) em tempo razoável.

Por que o resultado é o mesmo, passo a passo
--------------------------------------------
Sem mutação, um sítio só pode virar cooperador se houver um cooperador na sua vizinhança
fechada (ele copia um vizinho, ou a si mesmo). Um desertor a distância (de Chebyshev) >= 2 de
todos os cooperadores só vê desertores e buracos: continua desertor. Logo, num passo, só mudam
sítios a distância <= 1 da colônia (a "região de atualização"). A decisão de um desses sítios
usa os ganhos de sítios a distância <= 2, e cada ganho usa as estratégias a distância <= 3.
A janela tem margem MARGEM = 4 >= 3 em volta da caixa que contém os cooperadores: dentro dela,
os núcleos de engine_v2 fazem exatamente as mesmas contas que fariam na rede inteira (a borda
periódica da janela só afeta sítios a distância 4, cujos valores não são usados). Fora da
região de atualização nada muda, e o estado completo é copiado de volta.

Parada (idêntica à de uma_rodada, na mesma ordem): (i) alcance — algum cooperador num sítio da
borda (distância desembrulhada >= L//2 - 1); (ii) extinção; (iii) estado repetido. O estado
completo da rede é determinado pela caixa dos cooperadores e pelo conteúdo dela (fora da caixa
só há desertores e os buracos fixos), então a impressão digital usada aqui é o resumo BLAKE2b de
128 bits de (caixa, conteúdo): dois estados têm a mesma impressão digital se e só se são iguais
(a menos de colisões do resumo, ~1e-38 por par), exatamente como o resumo da rede inteira de
uma_rodada. O desfecho, a fração do aglomerado ocupada no fim e o instante da decisão saem
iguais; conferir() verifica isso contra uma_rodada, semente a semente.

Uso (na pasta scripts_figuras, a mesma de engine_v2.py):
    python rodada_janela.py --conferir      # ~2-5 min: compara com uma_rodada em 120 realizações
    python rodada_janela.py --medir 401     # tempo por realização, janela x rede inteira
Não altera nenhum arquivo existente e não grava nada.
"""
import hashlib
import os
import sys
import time

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import varredura_limiar_dinamico as V  # noqa: E402

motor = V.motor
MARGEM = 4
NUCLEO = 'fundido'      # 'fundido' (padrão, rápido) ou 'original' (núcleos de engine_v2 na janela)

from numba import njit  # noqa: E402


# vizinhança de Moore na ordem de motor.gerar_vizinhanca('moore', 1) (conferida em conferir())
DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int64)
DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int64)
_EH_C = np.array([1, 0, 0], dtype=np.int64)    # 1 se a estratégia é C (0), 0 se D (1) ou buraco (2)
_EH_D = np.array([0, 1, 0], dtype=np.int64)
_MENOS_INF = -1.0e300


@njit(cache=True)
def _passo_fundido(g8, L, r0, r1, c0, c1, R, S, T, P, comp, borda):
    """Um passo síncrono de imitar o melhor (desempate por inércia), só em volta da caixa
    [r0, r1] x [c0, c1] que contém os cooperadores.

    Ganhos: as mesmas expressões de censo_e_payoff_numba, n_c*R + n_d*S (cooperador) e
    n_c*T + n_d*P (desertor), em float64, com n_c e n_d os vizinhos de Moore C e D (inteiros
    exatos, contados aqui por somas 3 x 3). Escolha: a regra de escolha_racional_numba com K = 0
    (percorre a vizinhança, troca no ganho estritamente maior, volta à própria estratégia no
    empate) dá sempre o mesmo que "fica com a própria estratégia se e só se o maior ganho entre
    os sítios dessa estratégia na vizinhança fechada é >= o maior ganho entre os da outra";
    calcula-se essa forma, com dois máximos 3 x 3 (buracos fora dos dois). Nenhuma conta muda de
    ordem num valor em ponto flutuante: as somas são de inteiros e o máximo é exato.

    Exige 2 <= r0, r1 <= L-3 (idem colunas), o que vale antes do alcance. Devolve (n_x, alcance,
    nr0, nr1, nc0, nc1): cooperadores no aglomerado da colônia, se algum deles está na borda, e
    a nova caixa de TODOS os cooperadores (nr1 = -1 se não houver)."""
    H = r1 - r0 + 7                    # caixa + 3 de cada lado
    W = c1 - c0 + 7
    G = np.empty((H, W), np.int8)
    seguro = (r0 >= 3) and (c0 >= 3) and (r1 <= L - 4) and (c1 <= L - 4)
    if seguro:
        for i in range(H):
            for j in range(W):
                G[i, j] = g8[r0 - 3 + i, c0 - 3 + j]
    else:
        for i in range(H):
            r = (r0 - 3 + i) % L
            for j in range(W):
                G[i, j] = g8[r, (c0 - 3 + j) % L]
    # somas de 3 na linha (colunas j..j+2 de G)
    RC = np.empty((H, W - 2), np.int32)
    RD = np.empty((H, W - 2), np.int32)
    for i in range(H):
        for j in range(W - 2):
            a = G[i, j]
            b = G[i, j + 1]
            c = G[i, j + 2]
            RC[i, j] = _EH_C[a] + _EH_C[b] + _EH_C[c]
            RD[i, j] = _EH_D[a] + _EH_D[b] + _EH_D[c]
    # ganhos na caixa + 2: (i, j) <-> G[i + 1, j + 1]; buraco ou estratégia oposta: -inf
    PC = np.empty((H - 2, W - 2), np.float64)
    PD = np.empty((H - 2, W - 2), np.float64)
    for i in range(H - 2):
        for j in range(W - 2):
            st = G[i + 1, j + 1]
            n_c = RC[i, j] + RC[i + 1, j] + RC[i + 2, j] - _EH_C[st]
            n_d = RD[i, j] + RD[i + 1, j] + RD[i + 2, j] - _EH_D[st]
            if st == 0:
                PC[i, j] = n_c * R + n_d * S
                PD[i, j] = _MENOS_INF
            elif st == 1:
                PC[i, j] = _MENOS_INF
                PD[i, j] = n_c * T + n_d * P
            else:
                PC[i, j] = _MENOS_INF
                PD[i, j] = _MENOS_INF
    # máximos de 3 na linha, depois na coluna; região de atualização = caixa + 1:
    # (i, j) <-> G[i + 2, j + 2] <-> PC[i + 1, j + 1]
    MC = np.empty((H - 2, W - 4), np.float64)
    MD = np.empty((H - 2, W - 4), np.float64)
    for i in range(H - 2):
        for j in range(W - 4):
            x = PC[i, j]
            y = PC[i, j + 1]
            z = PC[i, j + 2]
            m = x if x > y else y
            MC[i, j] = m if m > z else z
            x = PD[i, j]
            y = PD[i, j + 1]
            z = PD[i, j + 2]
            m = x if x > y else y
            MD[i, j] = m if m > z else z
    hu = H - 4
    wu = W - 4
    n_x = 0
    alc = False
    nr0 = L
    nr1 = -1
    nc0 = L
    nc1 = -1
    for i in range(hu):
        r = r0 - 1 + i
        for j in range(wu):
            minha = G[i + 2, j + 2]
            if minha == 2:
                continue
            x = MC[i, j]
            y = MC[i + 1, j]
            z = MC[i + 2, j]
            m = x if x > y else y
            mc = m if m > z else z
            x = MD[i, j]
            y = MD[i + 1, j]
            z = MD[i + 2, j]
            m = x if x > y else y
            md = m if m > z else z
            c = c0 - 1 + j
            if mc > md or (mc == md and minha == 0):
                g8[r, c] = 0
                if r < nr0:
                    nr0 = r
                if r > nr1:
                    nr1 = r
                if c < nc0:
                    nc0 = c
                if c > nc1:
                    nc1 = c
                if comp[r, c]:
                    n_x += 1
                    if borda[r, c]:
                        alc = True
            else:
                g8[r, c] = 1
    return n_x, alc, nr0, nr1, nc0, nc1


def _impressao(g8, r0, r1, c0, c1):
    """Resumo de 128 bits do estado: caixa dos cooperadores + conteúdo da caixa."""
    h = hashlib.blake2b(digest_size=16)
    h.update(np.array([r0, r1, c0, c1], dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(g8[r0:r1 + 1, c0:c1 + 1]).tobytes())
    return h.digest()


def _caixa(rs, cs):
    return int(rs.min()), int(rs.max()), int(cs.min()), int(cs.max())


def uma_rodada_janela(L, p, semente, directions, t_max=None, nucleo=None):
    """Mesma assinatura e mesmo retorno de V.uma_rodada: (codigo, fracao, t).
    codigo: 0 travou (ciclo ou extinção), 1 alcançou, 2 indeciso. t_max padrão: V.T_MAX.
    nucleo: 'fundido' (padrão) ou 'original' (os núcleos de engine_v2, aplicados à janela)."""
    t_max = V.T_MAX if t_max is None else t_max
    nucleo = NUCLEO if nucleo is None else nucleo
    np.random.seed(semente)
    grid, paredes, colonia, origem = motor.inicializar_universo(L, p_buracos=p, p_coop=0.0)
    ativo, ell, ux, uy = motor.construir_substrato(grid, colonia, origem, L, directions)
    comp = ell >= 0
    n_comp = max(int(comp.sum()), 1)
    borda = comp & (np.maximum(np.abs(ux), np.abs(uy)) >= L // 2 - 1)
    PM = motor.matriz_payoff()
    R, S, T, P = PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1]
    inv = motor.ESTRATEGIA_INVASOR
    di = np.zeros((1, 1), np.int32)
    du = np.zeros((1, 1))
    g8 = grid.astype(np.int8)
    del grid, ell, ux, uy, ativo

    rs, cs = np.nonzero(g8 == inv)
    if len(rs) == 0:        # colônia inicial toda coberta por buracos (não acontece com 9 x 9)
        return (0, 0.0, 1) if t_max >= 1 else (2, 0.0, 0)
    caixa = _caixa(rs, cs)
    vistos = {_impressao(g8, *caixa)}
    res = 'indeciso'
    t = 0
    for t in range(1, t_max + 1):
        r0, r1, c0, c1 = caixa
        h, w = r1 - r0 + 1, c1 - c0 + 1
        lado = max(h, w) + 2 * MARGEM
        if nucleo == 'fundido' and r0 >= 2 and c0 >= 2 and r1 <= L - 3 and c1 <= L - 3:
            n_x, alc, nr0, nr1, nc0, nc1 = _passo_fundido(g8, L, r0, r1, c0, c1, R, S, T, P,
                                                          comp, borda)
            if alc:
                res = 'alcancou'
                break
            if n_x == 0:
                res = 'travou'
                break
            caixa = (nr0, nr1, nc0, nc1)
            hsh = _impressao(g8, *caixa)
            if hsh in vistos:
                res = 'travou'
                break
            vistos.add(hsh)
            continue
        if nucleo != 'fundido' and lado <= L and r0 >= 1 and c0 >= 1 and r1 <= L - 2 and c1 <= L - 2:
            linhas = np.arange(r0 - MARGEM, r0 - MARGEM + lado) % L
            colunas = np.arange(c0 - MARGEM, c0 - MARGEM + lado) % L
            jan = g8[np.ix_(linhas, colunas)].astype(np.int32)
            _, _, pay = motor.censo_e_payoff_numba(jan, lado, R, S, T, P, directions)
            nova = motor.escolha_racional_numba(jan, pay, lado, 0.0, 0.0, directions, di, du)
            # região de atualização: caixa + 1 (índices da janela de MARGEM-1 a MARGEM+h)
            ur = slice(MARGEM - 1, MARGEM + h + 1)
            uc = slice(MARGEM - 1, MARGEM + w + 1)
            lr, lc = linhas[ur], colunas[uc]
            bloco = nova[ur, uc].astype(np.int8)
            g8[np.ix_(lr, lc)] = bloco
            i, j = np.nonzero(bloco == inv)
            rs, cs = lr[i], lc[j]
        else:
            # caixa encostada na borda da rede (só nos últimos passos antes do alcance):
            # o passo da rede inteira, exatamente como em uma_rodada
            g32 = g8.astype(np.int32)
            _, _, pay = motor.censo_e_payoff_numba(g32, L, R, S, T, P, directions)
            g8 = motor.escolha_racional_numba(g32, pay, L, 0.0, 0.0, directions, di, du).astype(np.int8)
            rs, cs = np.nonzero(g8 == inv)
        # X = cooperadores no aglomerado da colônia (sem mutação, são todos os cooperadores)
        dentro = comp[rs, cs]
        xr, xc = rs[dentro], cs[dentro]
        if len(xr) and borda[xr, xc].any():
            res = 'alcancou'
            break
        if len(xr) == 0:
            res = 'travou'
            break
        caixa = _caixa(rs, cs)
        if caixa[0] == 0 or caixa[2] == 0 or caixa[1] == L - 1 or caixa[3] == L - 1:
            # não acontece antes do alcance (esses sítios são de borda); guarda contra embrulho
            raise RuntimeError('caixa da colônia atravessou a borda da rede sem alcance')
        hsh = _impressao(g8, *caixa)
        if hsh in vistos:
            res = 'travou'
            break
        vistos.add(hsh)
    codigo = {'travou': 0, 'alcancou': 1, 'indeciso': 2}[res]
    X = (g8 == inv) & comp
    return codigo, round(float(X.sum()) / n_comp, 6), t


# ==============================================================================
# CONFERÊNCIA CONTRA uma_rodada
# ==============================================================================
CASOS_CONFERIR = [
    # (b, L, p, sementes): perto e longe do limiar, nos degraus, acima de 5/3, rede limpa
    (1.07, 51, 0.40, range(0, 20)), (1.07, 101, 0.36, range(0, 20)), (1.07, 101, 0.30, range(0, 5)),
    (1.29, 101, 0.36, range(0, 15)), (1.367, 101, 0.22, range(0, 10)), (1.45, 101, 0.22, range(0, 10)),
    (1.55, 101, 0.14, range(0, 10)), (1.633, 101, 0.16, range(0, 10)), (1.70, 51, 0.10, range(0, 5)),
    (1.07, 51, 0.0, range(0, 2)), (1.24, 201, 0.36, range(0, 8)), (1.07, 201, 0.38, range(0, 5)),
]


def conferir_um_passo(n=3000, verbose=True, semente=7):
    """Um passo do núcleo da janela contra um passo da rede inteira (núcleos de engine_v2), em
    configurações aleatórias: cooperadores, desertores e buracos sorteados no interior de uma rede
    pequena, b sorteado entre os limiares k/m e também EXATAMENTE neles (empates de ganho), com
    eps = 1e-5 e eps = 0. Compara a rede inteira depois do passo e a caixa devolvida."""
    d = motor.gerar_vizinhanca('moore', 1)
    rng = np.random.default_rng(semente)
    di = np.zeros((1, 1), np.int32)
    du = np.zeros((1, 1))
    kms = [k / m for m in range(1, 9) for k in range(m, 2 * m + 1)]
    ruins = 0
    for it in range(n):
        L = int(rng.integers(9, 40))
        b = float(rng.choice(kms)) if it % 3 == 0 else float(rng.uniform(0.9, 2.1))
        eps = 0.0 if it % 2 else 1e-5
        pr = rng.dirichlet([1, 1, 1])
        g = np.ones((L, L), np.int32)
        r0, c0 = int(rng.integers(2, L - 2)), int(rng.integers(2, L - 2))
        r1, c1 = int(rng.integers(r0, L - 2)), int(rng.integers(c0, L - 2))
        g[r0:r1 + 1, c0:c1 + 1] = rng.choice(3, size=(r1 - r0 + 1, c1 - c0 + 1), p=pr)
        g[rng.random((L, L)) < 0.15 * rng.random()] = 2      # buracos também fora da caixa
        g[r0, c0] = 0                                       # ao menos um cooperador
        rs, cs = np.nonzero(g == 0)
        cx = (int(rs.min()), int(rs.max()), int(cs.min()), int(cs.max()))
        PM = np.array([[1.0, 0.0], [b, eps]])
        _, _, pay = motor.censo_e_payoff_numba(g, L, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1], d)
        ref = motor.escolha_racional_numba(g, pay, L, 0.0, 0.0, d, di, du)
        g8 = g.astype(np.int8)
        comp = np.ones((L, L), bool)
        borda = np.zeros((L, L), bool)
        n_x, alc, nr0, nr1, nc0, nc1 = _passo_fundido(g8, L, *cx, PM[0, 0], PM[0, 1], PM[1, 0], PM[1, 1],
                                                       comp, borda)
        rs, cs = np.nonzero(ref == 0)
        cx_ref = (int(rs.min()), int(rs.max()), int(cs.min()), int(cs.max())) if len(rs) else None
        ok = np.array_equal(ref.astype(np.int8), g8) and n_x == len(rs) and \
            (cx_ref is None and nr1 == -1 or cx_ref == (nr0, nr1, nc0, nc1))
        if not ok:
            ruins += 1
            if verbose and ruins <= 5:
                print(f'  DIFERENTE no passo aleatório {it}: L = {L}, b = {b}, eps = {eps}', flush=True)
    if verbose:
        print(f'  um passo em configurações aleatórias: {n - ruins} de {n} iguais à rede inteira', flush=True)
    return ruins == 0


def conferir(casos=CASOS_CONFERIR, t_max=3000, verbose=True):
    d = motor.gerar_vizinhanca('moore', 1)
    if not (np.array_equal(d[:, 0], DR) and np.array_equal(d[:, 1], DC)):
        raise RuntimeError('a vizinhança de engine_v2 não é a esperada por rodada_janela.py')
    total = iguais = 0
    t_ref = t_jan = 0.0
    for b, L, p, sementes in casos:
        V.configurar_motor(b)
        for s in sementes:
            V.T_MAX = t_max
            t0 = time.time()
            ref = V.uma_rodada(L, p, V.SEMENTE_BASE + s, d)
            t1 = time.time()
            jan = uma_rodada_janela(L, p, V.SEMENTE_BASE + s, d, t_max, 'fundido')
            t2 = time.time()
            ori = uma_rodada_janela(L, p, V.SEMENTE_BASE + s, d, t_max, 'original')
            t_ref += t1 - t0
            t_jan += t2 - t1
            total += 1
            ok = tuple(ref) == tuple(jan) == tuple(ori)
            iguais += ok
            if verbose and not ok:
                print(f'  DIFERENTE: b = {b}, L = {L}, p = {p}, semente {s}: uma_rodada {ref}, '
                      f'janela {jan}, janela com os núcleos de engine_v2 {ori}', flush=True)
    if verbose:
        print(f'  conferência: {iguais} de {total} realizações iguais nas três versões (desfecho, fração e '
              f'instante); tempo {t_ref:.0f} s na rede inteira, {t_jan:.0f} s na janela', flush=True)
    return iguais == total, iguais, total


def medir(L, b=1.07, ps=(0.35, 0.37), n=2, t_max=6000):
    d = motor.gerar_vizinhanca('moore', 1)
    V.configurar_motor(b)
    V.T_MAX = t_max
    uma_rodada_janela(51, 0.3, 1, d, 50)         # compila
    for p in ps:
        for s in range(n):
            t0 = time.time()
            r = uma_rodada_janela(L, p, V.SEMENTE_BASE + s, d, t_max)
            t1 = time.time()
            linha = f'  L = {L}, b = {b}, p = {p}, semente {s}: janela {t1 - t0:7.1f} s {r}'
            if '--inteira' in sys.argv:
                ref = V.uma_rodada(L, p, V.SEMENTE_BASE + s, d)
                linha += f' | rede inteira {time.time() - t1:7.1f} s {"igual" if tuple(ref) == tuple(r) else "DIFERENTE"}'
            print(linha, flush=True)


if __name__ == '__main__':
    if '--conferir' in sys.argv:
        ok1 = conferir_um_passo()
        ok, _, _ = conferir()
        print('  ' + ('TUDO IGUAL' if ok and ok1 else 'HÁ DIFERENÇAS: mande esta saída'))
    elif '--medir' in sys.argv:
        medir(int(sys.argv[sys.argv.index('--medir') + 1]))
    else:
        print(__doc__)
