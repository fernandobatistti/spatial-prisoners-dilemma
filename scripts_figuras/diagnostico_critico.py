"""
Diagnóstico do teste perto do limiar (Seção 5.3.4). Só lê os dados gravados por
espalhamento_rmedio.py --critico (e, como calibração, os de L = 401 da Seção 5.3.3); não simula.
Leva menos de um minuto.

    python diagnostico_critico.py            # b = 1,07, todos os tamanhos encontrados

Grava resultados_verificacao/diagnostico_critico.txt. Responde a quatro perguntas:

1. As barras de erro são confiáveis? Para o expoente efetivo publicado (média ponderada pela
   massa sobre as realizações válidas, corte de 90%), compara o erro do bootstrap (200
   reamostragens das sementes) com o do jackknife (cada semente deixada de fora uma vez), dá a
   maior mudança provocada por uma única semente e o número efetivo de realizações dos pesos da
   média no instante maior do par, n_ef = (soma N)^2 / (soma N^2).
2. A saída das colônias pela janela distorce o expoente? Compara o estimador publicado com o de
   conjunto fixo, que usa nos dois instantes do par só as realizações ainda válidas no maior.
   (Valores no par de instantes mais próximo de cada t, sem interpolação.)
3. A fração sem ciclo detectado mede a sobrevivência da frente? Compara-a com a fração das
   realizações cuja frente química (o máximo de ell_max até o instante) avançou entre t/2 e t;
   quem já saiu da janela conta como frente que avança. Conta também as realizações "sem ciclo,
   mas paradas": sem ciclo detectado e sem avanço da frente entre t/2 e t.
4. A colônia é compacta ou fractal? Para cada realização, a inclinação de ln N contra ln Rg^2
   enquanto a geometria é válida e N >= 1000, vezes dois, estima a dimensão de massa: 2 numa
   colônia compacta (com buracos espalhados), 91/48 ~ 1,90 num aglomerado de percolação.
   Os mesmos números para L = 401, longe do limiar, calibram o estimador.
"""
import collections
import io
import json
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
N0 = 9
FRACAO_VALIDA = 0.9
T_REFS = (100, 300, 450, 1000)
B = 1.07


def matriz(S, campo):
    return np.array([[np.nan if x is None else x for x in s[campo]] for s in S], float)


def media_massa(S, campo='R2_origem'):
    M, N = matriz(S, campo), matriz(S, 'N_col')
    V = matriz(S, 'valido_geom') == 1
    w = np.where(V & np.isfinite(M), N, 0.0)
    with np.errstate(all='ignore'):
        y = np.nansum(np.where(w > 0, M * N, 0.0), 0) / w.sum(0)
    ok = V.mean(0) >= FRACAO_VALIDA
    j = len(ok) if ok.all() else int(np.argmin(ok))
    y[j:] = np.nan
    return y


def alfa_eff(y, T):
    tt, aa = [], []
    for i in range(len(T)):
        j = np.searchsorted(T, 2 * T[i])
        if j < len(T) and np.isfinite(y[i]) and np.isfinite(y[j]) and y[i] > 0:
            tt.append(np.sqrt(T[i] * T[j]))
            aa.append(np.log(y[j] / y[i]) / np.log(T[j] / T[i]))
    return np.array(tt), np.array(aa)


def em_t(y, T, t_ref):
    tt, aa = alfa_eff(y, T)
    if len(tt) > 2 and tt[0] <= t_ref <= tt[-1]:
        return float(np.interp(np.log(t_ref), np.log(tt), aa))
    return np.nan


def par(T, t_ref):
    """o par (i, j), com T[j] ~ 2 T[i], cuja média geométrica fica mais perto de t_ref"""
    melhor = None
    for i in range(len(T)):
        j = int(np.searchsorted(T, 2 * T[i]))
        if j >= len(T):
            break
        d = abs(np.log(np.sqrt(T[i] * T[j]) / t_ref))
        if melhor is None or d < melhor[0]:
            melhor = (d, i, j)
    return (melhor[1], melhor[2]) if melhor and melhor[0] < np.log(1.3) else (None, None)


def ler_critico(L):
    pasta = os.path.join(AQUI, f'espalhamento_rmedio_critico_b{B:.4f}_L{L}_moore1_n0{N0}')
    meta = json.load(open(os.path.join(pasta, 'meta.json'), encoding='utf-8'))
    D = collections.defaultdict(list)
    for l in open(os.path.join(pasta, 'rmedio.jsonl'), encoding='utf-8'):
        if l.strip():
            r = json.loads(l)
            if int(r['L']) == L:
                D[round(float(r['p']), 6)].append((int(r['s']), r['serie']))
    T = np.array(meta['instantes'], float)
    return T, meta, {p: sorted(v, key=lambda x: x[0]) for p, v in D.items()}


def ler_401():
    arq = os.path.join(AQUI, f'espalhamento_rmedio_b{B:.4f}_moore1_n0{N0}', 'rmedio.jsonl')
    if not os.path.exists(arq):
        return None
    D = collections.defaultdict(list)
    for l in open(arq, encoding='utf-8'):
        if l.strip():
            r = json.loads(l)
            if int(r['L']) == 401:
                D[round(float(r['p']), 6)].append((int(r['s']), r['serie']))
    T = np.array(sorted(set(np.unique(np.geomspace(1, 2000, 60).astype(int)).tolist())), float)
    return T, {p: sorted(v, key=lambda x: x[0]) for p, v in D.items()}


def dimensao_massa(S):
    """2 x inclinação de ln N contra ln Rg^2, por realização, com N >= 1000 e geometria válida"""
    N, G, V = matriz(S, 'N_col'), matriz(S, 'rg2'), matriz(S, 'valido_geom') == 1
    D = []
    for k in range(len(S)):
        ok = V[k] & np.isfinite(N[k]) & np.isfinite(G[k]) & (N[k] >= 1000) & (G[k] > 0)
        pares = sorted(set(zip(N[k][ok], G[k][ok])))
        if len(pares) < 5:
            continue
        n, g = np.array(pares).T
        if g.max() / g.min() < 3:
            continue
        D.append(2 * np.polyfit(np.log(g), np.log(n), 1)[0])
    return np.array(D)


def frente_avanca(S, T):
    """True se o máximo de ell_max até t_k cresceu desde o último instante <= t_k/2, ou se a
    realização já saiu da janela (frente que avançou até a borda)"""
    E = matriz(S, 'ell_max')
    V = matriz(S, 'valido_geom') == 1
    M = np.fmax.accumulate(np.where(np.isfinite(E), E, -1.0), axis=1)
    saiu = ~V & (np.cumsum(V[:, ::-1], axis=1)[:, ::-1] == 0)       # inválida daqui até o fim
    viva = np.zeros_like(V)
    for k in range(len(T)):
        kk = int(np.searchsorted(T, T[k] / 2, side='right')) - 1
        if kk < 0 or kk >= k:
            viva[:, k] = True
            continue
        viva[:, k] = (M[:, k] > M[:, kk]) | saiu[:, k]
    return viva


def bloco(nome, T, Dp, buf, com_ativa=True, rng=None):
    def out(s=''):
        print(s)
        buf.write(s + '\n')

    out('=' * 100)
    out(nome)
    out('=' * 100)
    out('1 e 2. Expoente efetivo publicado (pub, interpolado em t) e no par de instantes mais próximo '
        '(par, sem interpolação),')
    out('       erro do bootstrap (EPb) e do jackknife (EPj), maior influência de uma semente (dmax, '
        'semente), n_ef no instante maior,')
    out('       e o estimador de conjunto fixo (fixo), só com as realizações válidas no instante maior '
        '(nval).')
    out(f'{"p":>7} {"t":>5} {"pub":>6} {"EPb":>5} {"EPj":>5} {"dmax":>5} {"sem":>4} {"par":>6} '
        f'{"fixo":>6} {"nval":>4} {"n_ef":>5}')
    for p in sorted(Dp):
        sem = [s for s, _ in Dp[p]]
        S = [x for _, x in Dp[p]]
        y = media_massa(S)
        N = matriz(S, 'N_col')
        R = matriz(S, 'R2_origem')
        V = matriz(S, 'valido_geom') == 1
        for tr in T_REFS:
            a = em_t(y, T, tr)
            if not np.isfinite(a):
                continue
            bs = [em_t(media_massa([S[i] for i in rng.integers(0, len(S), len(S))]), T, tr)
                  for _ in range(200)]
            bs = np.array([x for x in bs if np.isfinite(x)])
            jk = np.array([em_t(media_massa(S[:k] + S[k + 1:]), T, tr) for k in range(len(S))])
            okj = np.isfinite(jk)
            n = okj.sum()
            epj = np.sqrt((n - 1) / n * np.sum((jk[okj] - jk[okj].mean()) ** 2)) if n > 2 else np.nan
            dk = np.where(okj, np.abs(jk - a), -1)
            kmax = int(np.argmax(dk))
            i, j = par(T, tr)
            a_par = a_fix = np.nan
            nval = 0
            n_ef = np.nan
            if i is not None and np.isfinite(y[i]) and np.isfinite(y[j]):
                a_par = np.log(y[j] / y[i]) / np.log(T[j] / T[i])
                K = V[:, j] & np.isfinite(R[:, j]) & np.isfinite(R[:, i])
                nval = int(K.sum())
                if nval > 2:
                    yi = np.sum(N[K, i] * R[K, i]) / np.sum(N[K, i])
                    yj = np.sum(N[K, j] * R[K, j]) / np.sum(N[K, j])
                    a_fix = np.log(yj / yi) / np.log(T[j] / T[i])
                    w = N[K, j]
                    n_ef = w.sum() ** 2 / np.sum(w ** 2)
            out(f'{p:7.3f} {tr:5d} {a:6.3f} {np.std(bs) if len(bs) > 10 else np.nan:5.3f} {epj:5.3f} '
                f'{dk[kmax]:5.3f} {sem[kmax]:4d} {a_par:6.3f} {a_fix:6.3f} {nval:4d} {n_ef:5.1f}')
    out()
    out('3. Fração sem ciclo detectado (P_ciclo) e fração com a frente avançando entre t/2 e t '
        '(P_frente); "paradas": sem ciclo')
    out('   detectado, dentro da janela, mas sem avanço da frente entre t/2 e t.')
    out(f'{"p":>7} ' + ' '.join(f'{"t~" + str(tr):>22}' for tr in T_REFS))
    out(f'{"":>7} ' + ' '.join(f'{"P_ciclo P_frente parad":>22}' for _ in T_REFS))
    for p in sorted(Dp):
        S = [x for _, x in Dp[p]]
        viva = frente_avanca(S, T)
        V = matriz(S, 'valido_geom') == 1
        A = (matriz(S, 'ativa') == 1) if com_ativa else np.ones_like(V)
        cel = []
        for tr in T_REFS:
            k = int(np.argmin(np.abs(np.log(T / tr))))
            if abs(np.log(T[k] / tr)) > np.log(1.3) or T[k] > T[-1]:
                cel.append(f'{"---":>22}')
                continue
            pc = A[:, k].mean() if com_ativa else np.nan
            pf = viva[:, k].mean()
            par_ = int((A[:, k] & V[:, k] & ~viva[:, k]).sum()) if com_ativa else -1
            cel.append(f'{pc:7.2f} {pf:8.2f} {par_:5d}')
        out(f'{p:7.3f} ' + ' '.join(cel))
    out()
    out('4. Dimensão de massa por realização, 2 x d ln N / d ln Rg^2 com N >= 1000 '
        '(compacta: 2; percolação: 1,90)')
    out(f'{"p":>7} {"n":>4} {"mediana":>8} {"quartil 1":>10} {"quartil 3":>10}')
    for p in sorted(Dp):
        S = [x for _, x in Dp[p]]
        d = dimensao_massa(S)
        if len(d) >= 3:
            q1, q2, q3 = np.percentile(d, [25, 50, 75])
            out(f'{p:7.3f} {len(d):4d} {q2:8.3f} {q1:10.3f} {q3:10.3f}')
        else:
            out(f'{p:7.3f} {len(d):4d} {"---":>8}')
    out()


def main():
    buf = io.StringIO()
    rng = np.random.default_rng(7)
    achou = False
    for L in (1001, 2001, 4001):
        try:
            T, meta, Dp = ler_critico(L)
        except FileNotFoundError:
            continue
        achou = True
        bloco(f'b = {B}, L = {L}, T_MAX = {meta["t_max"]} (teste perto do limiar)', T, Dp, buf, True, rng)
    ref = ler_401()
    if ref is not None:
        T, Dp = ref
        bloco(f'Calibração: b = {B}, L = 401, T_MAX = 2000 (Seção 5.3.3; sem a coluna "ativa")',
              T, Dp, buf, False, rng)
    if not achou:
        print('[aviso] nenhuma pasta espalhamento_rmedio_critico_* encontrada; só a calibração.')
    pasta = os.path.join(AQUI, 'resultados_verificacao')
    os.makedirs(pasta, exist_ok=True)
    open(os.path.join(pasta, 'diagnostico_critico.txt'), 'w', encoding='utf-8').write(buf.getvalue())
    print('-> resultados_verificacao/diagnostico_critico.txt')


if __name__ == '__main__':
    main()
