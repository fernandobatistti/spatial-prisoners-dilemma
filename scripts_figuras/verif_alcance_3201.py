"""
verif_alcance_3201.py — refaz por força bruta o alcance máximo de realizações do Teste 7 e compara cada um com o gravado
(Tabela 3.2). O Teste 7 conta quantas frentes passam de r = 800 e quantas chegam a r = 1599, em L = 3201, e o alcance máximo só era
calculado por dinamica_local.py.

O substrato é o mesmo, porque a rede tem de ser a mesma (semente 2000 + s). O cálculo é outro, e nada dele vem de dinamica_local.py:
  atualização  em cada passo, todos os sítios da caixa dos que já cooperaram, com uma casa em volta: fora dela, todo desertor só vê
               desertores e não muda;
  decisão      pelos ganhos, somados jogo a jogo nos oito vizinhos e guardados em inteiros, em unidades de 10^-5: 1, b e
               epsilon = 10^-5 são exatos nessas unidades. O sítio copia quem ganha mais na vizinhança fechada e, no empate, não muda;
  alcance      o critério do texto: o maior max(|X|, |Y|) entre os sítios que já cooperaram, com X e Y somados ao longo do caminho mais
               curto pelo substrato, refeito aqui por outra busca em largura. Ele só difere da distância direta ao centro em poucos
               sítios, perto da borda, a que se chega antes pelo outro lado da rede;
  ciclos       nenhum. Quem alcança a borda tem de chegar no mesmo passo. Quem ancorou é seguido por mais 5000 passos depois da
               decisão gravada, e o alcance não pode crescer.
São refeitas as 400 realizações de b = 1,29 e p = 0,350, o ponto que decide a ponta de baixo do intervalo (Seção 5.1), e, nos outros 17
pontos, as das 20 primeiras sementes que se decidem em até 10 000 passos.
Escrito com o Claude Opus 5.6.

    python verif_alcance_3201.py                 # todas: de 10 a 20 min com 15 processos
    python verif_alcance_3201.py --conferir      # um minuto: três sementes do ponto decisivo; não grava nada
    python verif_alcance_3201.py --processos 8   # combina com as opções acima

Retomável: Ctrl+C e o mesmo comando continua de onde parou. Lê teste7_moore1_eps1e-05_n09/resultados.jsonl e não o altera. Grava em
resultados_verificacao: verif_alcance_3201.jsonl (uma linha por realização: b, p, s, se alcançou, alcance máximo, passo em que ele
cresceu pela última vez, passo do alcance da borda ou o último seguido) e verif_alcance_3201.txt (a tabela). Memória: cerca de 0,2 GB por
processo.
"""
import json
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
GRAVADAS = os.path.join(AQUI, 'teste7_moore1_eps1e-05_n09', 'resultados.jsonl')
PASTA = os.path.join(AQUI, 'resultados_verificacao')
REFEITAS = os.path.join(PASTA, 'verif_alcance_3201.jsonl')
TABELA = os.path.join(PASTA, 'verif_alcance_3201.txt')
L_GRANDE, LADO, SEMENTE_BASE = 3201, 9, 2000
DECISIVO, POR_PONTO, T_MAX, A_MAIS = (1.29, 0.35), 20, 10000, 5000
UM = 100000                                   # o ganho 1, em unidades de 10^-5; epsilon vale 1 unidade


@njit(cache=True)
def _pelo_outro_lado(vivo, L, lado):
    """Os sítios em que max(|X|, |Y|), com X e Y somados ao longo do caminho mais curto a partir da colônia inicial, não é a distância
    direta ao centro: as linhas, as colunas e o valor em cada um."""
    centro, h = L // 2, lado // 2
    x, y = np.zeros((L, L), np.int16), np.zeros((L, L), np.int16)
    visto = np.zeros((L, L), np.bool_)
    fila = np.empty((L * L, 2), np.int16)
    fim = ini = n = 0
    for r in range(centro - h, centro + h + 1):
        for q in range(centro - h, centro + h + 1):
            if vivo[r, q]:
                visto[r, q], x[r, q], y[r, q] = True, q - centro, r - centro
                fila[fim, 0], fila[fim, 1] = r, q
                fim += 1
    linhas, colunas, valor = np.empty(L * L, np.int16), np.empty(L * L, np.int16), np.empty(L * L, np.int16)
    while ini < fim:
        r, q = fila[ini, 0], fila[ini, 1]
        ini += 1
        e = max(abs(x[r, q]), abs(y[r, q]))
        if e != max(abs(q - centro), abs(r - centro)):
            linhas[n], colunas[n], valor[n] = r, q, e
            n += 1
        for a in range(-1, 2):
            for f in range(-1, 2):
                i, j = (r + a) % L, (q + f) % L
                if vivo[i, j] and not visto[i, j]:
                    visto[i, j], x[i, j], y[i, j] = True, x[r, q] + f, y[r, q] + a
                    fila[fim, 0], fila[fim, 1] = i, j
                    fim += 1
    return linhas[:n].copy(), colunas[:n].copy(), valor[:n].copy()


@njit(cache=True)
def _ganhos(ca, cb, cc, da, db, dc, b, x, y, k, m, pc, pd):
    """Os ganhos dos sítios de uma linha (cb: cooperadores; db: desertores), com a linha de cima e a de baixo. As fatias de entrada
    têm uma coluna a mais de cada lado. pc: ganho dos cooperadores, pd: dos desertores; -1 onde o sítio não é do tipo."""
    n = len(pc)
    for i in range(n + 2):
        x[i] = ca[i] + cb[i] + cc[i]
        y[i] = da[i] + db[i] + dc[i]
    x1, x2, y1, y2, c, d = x[1:], x[2:], y[1:], y[2:], cb[1:], db[1:]
    for i in range(n):
        k[i] = x[i] + x1[i] + x2[i] - c[i]    # vizinhos cooperadores
        m[i] = y[i] + y1[i] + y2[i] - d[i]    # vizinhos desertores
    for i in range(n):
        pc[i] = (UM * k[i] + 1) * c[i] - 1
        pd[i] = (b * k[i] + m[i] + 1) * d[i] - 1


@njit(cache=True)
def _decide(pa, pb, pc, qa, qb, qc, u, v, c, d, c_novo, d_novo):
    """A estratégia nova dos sítios de uma linha: a do maior ganho da vizinhança fechada; no empate, a que já tinham. Devolve quantos
    cooperam."""
    for i in range(len(pa)):
        u[i] = max(max(pa[i], pb[i]), pc[i])
        v[i] = max(max(qa[i], qb[i]), qc[i])
    u1, u2, v1, v2 = u[1:], u[2:], v[1:], v[2:]
    n = 0
    for i in range(len(c)):
        dos_c, dos_d = max(max(u[i], u1[i]), u2[i]), max(max(v[i], v1[i]), v2[i])
        z = (c[i] | d[i]) & ((dos_c > dos_d) | ((dos_c == dos_d) & (c[i] != 0)))
        c_novo[i] = z
        d_novo[i] = (c[i] | d[i]) ^ z
        n += z
    return n


@njit(cache=True)
def forca_bruta(vivo, L, b, lado, t_max, outros):
    """vivo: a rede sem buracos, com uma moldura periódica de duas casas. b: o ganho da tentação em unidades de 10^-5. outros: o que
    _pelo_outro_lado devolve. Devolve (se alcançou a borda, alcance máximo, passo em que ele cresceu pela última vez, passo em que
    parou)."""
    linhas, colunas, valor = outros
    perto = L                                                          # a menor distância direta entre esses sítios
    for i in range(len(linhas)):
        perto = min(perto, max(abs(linhas[i] - L // 2), abs(colunas[i] - L // 2)))
    N, centro, h, alvo = L + 4, L // 2 + 2, lado // 2, L // 2 - 1
    c = np.zeros((N, N), np.uint8)
    d = vivo.copy()
    r0 = k0 = N
    r1 = k1 = 0
    for r in range(centro - h, centro + h + 1):
        for q in range(centro - h, centro + h + 1):
            if vivo[r, q]:
                c[r, q], d[r, q] = 1, 0
                r0, r1, k0, k1 = min(r0, r), max(r1, r), min(k0, q), max(k1, q)
    c_novo, d_novo = c.copy(), d.copy()
    ext, t_ext = max(centro - r0, r1 - centro, centro - k0, k1 - centro), 0
    P, Q = np.empty((3, N), np.int32), np.empty((3, N), np.int32)      # os ganhos de três linhas seguidas
    x, y, k, m = np.empty(N, np.uint8), np.empty(N, np.uint8), np.empty(N, np.uint8), np.empty(N, np.uint8)
    u, v = np.empty(N, np.int32), np.empty(N, np.int32)
    for t in range(1, t_max + 1):
        a0, a1, b0, b1 = r0 - 1, r1 + 1, k0 - 1, k1 + 1                # a caixa dos que já cooperaram e uma casa em volta
        n, e0, e1, vivos = b1 - b0 + 3, b0 - 2, b1 + 3, 0
        for r in range(a0 - 1, a1 + 2):
            _ganhos(c[r - 1, e0:e1], c[r, e0:e1], c[r + 1, e0:e1], d[r - 1, e0:e1], d[r, e0:e1], d[r + 1, e0:e1], b, x, y, k, m,
                    P[r % 3, :n], Q[r % 3, :n])
            if r <= a0:
                continue
            i = r - 1                                                  # a linha de que as três vizinhas já têm ganho
            z = _decide(P[0, :n], P[1, :n], P[2, :n], Q[0, :n], Q[1, :n], Q[2, :n], u, v, c[i, b0:b1 + 1], d[i, b0:b1 + 1],
                        c_novo[i, b0:b1 + 1], d_novo[i, b0:b1 + 1])
            if z:
                vivos += z
                r0, r1 = min(r0, i), max(r1, i)
                if c_novo[i, b0]:
                    k0 = b0
                if c_novo[i, b1]:
                    k1 = b1
        c, c_novo, d, d_novo = c_novo, c, d_novo, d
        e = max(centro - r0, r1 - centro, centro - k0, k1 - centro)
        if e >= perto:
            for i in range(len(linhas)):
                if c[linhas[i] + 2, colunas[i] + 2]:
                    e = max(e, valor[i])
        if e > ext:
            ext, t_ext = e, t
        if ext >= alvo:
            return 1, ext, t_ext, t
        if vivos == 0:
            return 0, ext, t_ext, t
    return 0, ext, t_ext, t_max


def uma(b, p, s, t_max, L=L_GRANDE):
    np.random.seed(SEMENTE_BASE + s)
    vivo = np.ones(L * L, np.uint8)
    vivo[np.random.choice(L * L, int(round(L * L * p)), replace=False)] = 0
    vivo = vivo.reshape(L, L)
    return forca_bruta(np.pad(vivo, 2, mode='wrap'), L, int(round(b * UM)), LADO, t_max, _pelo_outro_lado(vivo, L, LADO))


def _faz(r):
    t0 = time.time()
    alc, ext, t_ext, t = uma(r['b'], r['p'], r['s'], r['t'] + (0 if r['alc'] == 1 else A_MAIS))
    return dict(b=r['b'], p=r['p'], s=r['s'], alc=int(alc), ext=int(ext), t_ext=int(t_ext), t=int(t), seg=round(time.time() - t0, 1))


def confere(r, g):
    """r: refeita; g: gravada. O mesmo desfecho, o mesmo alcance máximo, crescido pela última vez no mesmo passo e, em quem alcança a
    borda, o mesmo passo de chegada."""
    return r['alc'] == g['alc'] and r['ext'] == g['ext'] and r['t_ext'] == g['t_ext'] and (g['alc'] == 0 or r['t'] == g['t'])


def _iniciar():
    """Nos processos de trabalho, o Ctrl+C fica só com o principal, que os encerra."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def ler(arquivo):
    d = {}
    if os.path.exists(arquivo):
        for linha in open(arquivo, encoding='utf-8'):
            try:
                r = json.loads(linha)
                d[(r['b'], r['p'], r['s'])] = r
            except (ValueError, KeyError):
                pass
    return d


def main():
    G = ler(GRAVADAS)
    if len(G) != 7200:
        sys.exit(f'[ERRO] esperava as 7200 realizações do Teste 7 em {GRAVADAS}, achei {len(G)}')
    s0 = min(k[2] for k in G)
    alvo = [k for k, r in G.items() if k[:2] == DECISIVO or (k[2] < s0 + POR_PONTO and r['alc'] < 2 and r['t'] <= T_MAX)]
    n_proc = int(sys.argv[sys.argv.index('--processos') + 1]) if '--processos' in sys.argv else max(1, (os.cpu_count() or 2) - 1)
    uma(1.29, 0.35, 0, 5, L=51)                                        # compila antes de abrir os processos
    if '--conferir' in sys.argv:
        ruins = 0
        for k in [k for k in sorted(alvo) if k[:2] == DECISIVO][:3]:
            r = _faz(G[k])
            ruins += not confere(r, G[k])
            print(f'  b = {k[0]}, p = {k[1]}, semente {k[2]}: alcance {r["ext"]} (gravado: {G[k]["ext"]}), {r["seg"]} s')
        print('CONFERE' if not ruins else 'NÃO CONFERE: mande esta saída')
        return
    feitas = ler(REFEITAS)
    faltam = sorted((k for k in alvo if k not in feitas), key=lambda k: -G[k]['ext'] ** 2 * G[k]['t'])
    print(f'{len(alvo)} realizações; faltam {len(faltam)}; {n_proc} processos', flush=True)
    os.makedirs(PASTA, exist_ok=True)
    ini = ultimo = time.time()
    if faltam:
        cortada = os.path.exists(REFEITAS) and os.path.getsize(REFEITAS) and open(REFEITAS, 'rb').read()[-1:] != b'\n'
        ex = ProcessPoolExecutor(n_proc, initializer=_iniciar)
        try:
            with open(REFEITAS, 'a', encoding='utf-8', newline='\n') as f:
                f.write('\n' if cortada else '')
                for n, q in enumerate(as_completed([ex.submit(_faz, G[k]) for k in faltam]), 1):
                    f.write(json.dumps(q.result()) + '\n')
                    f.flush()
                    if time.time() - ultimo > 60 or n == len(faltam):
                        ultimo = time.time()
                        print(f'  {(ultimo - ini) / 60:6.1f} min: {n} de {len(faltam)}', flush=True)
        except KeyboardInterrupt:
            for q in list((ex._processes or {}).values()):
                q.terminate()
            sys.exit('\n[interrompido] O que terminou está gravado; o mesmo comando continua de onde parou.')
        ex.shutdown()
    R = ler(REFEITAS)
    linhas = ['O ALCANCE MÁXIMO DO TESTE 7 REFEITO POR FORÇA BRUTA: L = 3201, ganhos somados jogo a jogo, sem critério de ciclo', '',
              '      b       p   refeitas   iguais   alcançam a borda   passam de r = 800   seguidas por mais 5000 passos']
    pontos = sorted({k[:2] for k in alvo})
    for b, p in pontos:
        q = [k for k in alvo if k[:2] == (b, p)]
        linhas.append(f'{b:7.3f}{p:8.4f}{len(q):11d}{sum(confere(R[k], G[k]) for k in q):9d}{sum(R[k]["alc"] == 1 for k in q):19d}'
                      f'{sum(R[k]["ext"] >= 800 for k in q):20d}{sum(R[k]["alc"] == 0 for k in q):31d}')
    ruins = [k for k in alvo if not confere(R[k], G[k])]
    linhas += ['', f'{len(alvo) - len(ruins)} de {len(alvo)} iguais às gravadas em desfecho, alcance máximo e passo']
    linhas += [f'  DIFERENTE: {k}: {R[k]} x {G[k]}' for k in ruins]
    print('\n'.join(linhas))
    if all('seg' in R[k] for k in alvo):
        print(f'({sum(R[k]["seg"] for k in alvo) / 3600:.1f} h de processador)')
    with open(REFEITAS, 'w', encoding='utf-8', newline='\n') as f:            # em ordem e sem os tempos, para ser reprodutível
        f.writelines(json.dumps({c: v for c, v in R[k].items() if c != 'seg'}) + '\n' for k in sorted(alvo))
    with open(TABELA, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(linhas) + '\n')
    print('\n[gravado] resultados_verificacao/verif_alcance_3201.txt e .jsonl')


if __name__ == '__main__':
    main()
