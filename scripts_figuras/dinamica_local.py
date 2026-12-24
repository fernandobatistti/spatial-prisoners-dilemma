"""
dinamica_local.py — a invasão determinística atualizada só onde algo mudou, e a decisão das colônias por ciclos locais.

1. Atualização. O estado de um sítio no passo seguinte depende só dos sítios a até duas casas dele. Quem não tem, a até duas
casas, nenhum sítio que mudou no passo anterior repete a decisão que tomou. Basta, então, refazer as decisões em torno dos que
mudaram. É exato, e o custo do passo é proporcional ao número de sítios que mudam, e não à rede. A regra é a da razão crítica
(Apêndice A da dissertação): com k o maior número de vizinhos cooperadores entre os cooperadores da vizinhança fechada, e m o
mesmo entre os desertores, o sítio coopera se e só se k > b m.

2. Ciclos locais. O motor dá uma colônia por ancorada quando a rede inteira repete um estado. Uma colônia parada continua com
muitos sítios que oscilam, cada pedaço com o seu período, e a rede só se repete depois do mínimo múltiplo comum de todos, que
cresce com a área. Aqui a pergunta é feita por partes. Dois sítios que mudam ficam no mesmo grupo se a decisão de algum sítio
enxerga os dois. Um grupo que volta a um estado seu vai repetir o mesmo ciclo para sempre, enquanto nenhum sítio novo o tocar.
Ele é então guardado com o seu período e sai da conta; se a frente volta a tocá-lo, é adiantado até o passo certo e retomado.
O custo passa a ser o da parte da colônia que ainda não se repete. Quando não sobra nada para atualizar, a colônia está
ancorada, e isso não depende de teto de passos.

3. Bolsões. Alguns grupos grandes não voltam por inteiro, mas são feitos de pedaços que voltam. O critério, aí, é por sítio.
Numa janela de W passos em que os sítios que mudam são sempre os mesmos, seja P_i um período de cada um. Se, para toda decisão,
o mínimo múltiplo comum dos períodos dos sítios que ela enxerga é menor que W, a colônia está ancorada.
   Prova. Continue cada sítio com o seu período. Em qualquer passo, a situação que uma decisão enxerga já apareceu na janela, e
ali a regra deu esse mesmo resultado. A continuação obedece, portanto, à regra em todos os sítios e em todos os passos, e, como
a dinâmica é determinística, ela é a evolução. Só mudam os sítios que já mudavam, e a frente não sai do lugar. O item 2 é o
caso de um período só por grupo.
   Se nenhum dos dois critérios se cumpre até o teto, a colônia fica indecisa. Não há aproximação em nenhuma das decisões.

Além do desfecho, cada realização dá o alcance máximo, max(|X|, |Y|) sobre os sítios que já cooperaram, o passo em que ele
cresceu pela última vez e o passo do último sítio conquistado.

Uso (em Latex/scripts_figuras/):
    python dinamica_local.py --validar 51 101 201        refaz as realizações gravadas desses lados e compara uma a uma
    python dinamica_local.py --indecisas                 refaz as 282 que diagnostico_indecisos.py seguiu até 20 000 passos
    python dinamica_local.py --uma 1.45 3201 0.22 1000   uma realização: b, L, p e semente (400 ou mais)
Não altera nenhum dado: lê os resultados gravados e escreve só em resultados_verificacao/dinamica_local_*.txt.
Escrito com o Claude Opus 5.6.
"""
import argparse
import collections
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

LADO, SEMENTE_BASE = 9, 2000
# um número por sítio: k, de 0 a 8 vizinhos cooperadores, num cooperador; 16 + k num desertor; 32 + k num buraco
DESERTA, BURACO = 16, 32
JANELA_MIN, JANELA_MAX = 1 << 12, 1 << 17   # janelas do critério por sítio, em passos
EPOCA = 32                                  # a primeira época dos ciclos locais, em passos
GUARDA_MAX = 200000                         # só guarda grupos com sítios x período até isto, para acordá-los ser barato


@njit(cache=True)
def _volta(i, L):
    """Índice de linha ou coluna na rede periódica (i sai da rede por no máximo duas casas)."""
    return i + L if i < 0 else (i - L if i >= L else i)


@njit(cache=True)
def alcances(buraco, L, lado):
    """Busca em largura a partir da colônia inicial: o número de sítios do aglomerado e, em cada sítio dele, max(|X|, |Y|),
    com X e Y somados ao longo do caminho mais curto; -1 fora do aglomerado."""
    n = L * L
    centro, h = L // 2, lado // 2
    x, y = np.zeros(n, np.int16), np.zeros(n, np.int16)
    ext = np.full(n, -1, np.int16)
    fila = np.empty(n, np.int32)
    fim = 0
    for r in range(centro - h, centro + h + 1):
        for c in range(centro - h, centro + h + 1):
            i = r * L + c
            if not buraco[i]:
                x[i], y[i] = c - centro, r - centro
                ext[i] = max(abs(x[i]), abs(y[i]))
                fila[fim] = i
                fim += 1
    ini = 0
    while ini < fim:
        i = fila[ini]
        ini += 1
        r, c = i // L, i % L
        for a in range(-1, 2):
            for d in range(-1, 2):
                j = _volta(r + a, L) * L + _volta(c + d, L)
                if ext[j] < 0 and not buraco[j]:
                    x[j], y[j] = x[i] + d, y[i] + a
                    ext[j] = max(abs(x[j]), abs(y[j]))
                    fila[fim] = j
                    fim += 1
    return fim, ext


@njit(cache=True)
def _troca(lista, ini, fim, e, L):
    """Troca a estratégia dos sítios de lista[ini:fim] e acerta a contagem dos oito vizinhos de cada um."""
    for q in range(ini, fim):
        i = lista[q]
        u = 1 if e[i] >= DESERTA else -1
        e[i] -= DESERTA * u + u               # o u a mais compensa o próprio sítio, contado abaixo
        r, c = i // L, i % L
        if 0 < r < L - 1 and 0 < c < L - 1:
            for l in range(i - L, i + L + 1, L):
                e[l - 1] += u
                e[l] += u
                e[l + 1] += u
        else:
            for a in range(-1, 2):
                for d in range(-1, 2):
                    e[_volta(r + a, L) * L + _volta(c + d, L)] += u


@njit(cache=True)
def _coopera(j, e, L, b, dentro):
    """A decisão do sítio j para o passo seguinte, pela razão crítica. dentro: longe da emenda da rede periódica."""
    k = m = -1
    r, c = (0, 0) if dentro else (j // L, j % L)
    for a in range(-1, 2):
        for d in range(-1, 2):
            v = e[j + a * L + d] if dentro else e[_volta(r + a, L) * L + _volta(c + d, L)]
            if v < DESERTA:
                k = max(k, v)
            elif v < BURACO:
                m = max(m, v - DESERTA)
    # sem cooperador à vista, deserta; sem desertor, coopera; com os dois, vale a razão crítica
    return k >= 0 and (m < 0 or k > b * m)


@njit(cache=True)
def _proximas(mudaram, n_mud, e, marca, selo, L, b, novos):
    """Refaz a decisão dos sítios a até duas casas dos que mudaram e põe em novos os que trocam de estratégia. marca e selo
    evitam refazer duas vezes a mesma decisão no mesmo passo."""
    n = 0
    for q in range(n_mud):
        i = mudaram[q]
        r, c = i // L, i % L
        dentro = 2 < r < L - 3 and 2 < c < L - 3
        for a in range(-2, 3):
            for d in range(-2, 3):
                j = i + a * L + d if dentro else _volta(r + a, L) * L + _volta(c + d, L)
                if marca[j] != selo and e[j] < BURACO:
                    marca[j] = selo
                    if _coopera(j, e, L, b, dentro) == (e[j] >= DESERTA):
                        novos[n] = j
                        n += 1
    return n


@njit(cache=True)
def _sorteio_fixo(i):
    """Número de 64 bits fixo para cada i (splitmix64); a assinatura de um estado é o ou-exclusivo dos dos cooperadores."""
    z = np.uint64(i) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _raiz(pai, q):
    while pai[q] != q:
        pai[q] = pai[pai[q]]
        q = pai[q]
    return q


@njit(cache=True)
def _mmc(a, b):
    x, y = a, b
    while y:
        x, y = y, x % y
    return a // x * b


@njit(cache=True)
def _menor_periodo(x, W, f):
    """O menor P com x[t] = x[t + P] em toda a janela (W, se não há): função de prefixo de Knuth, Morris e Pratt."""
    f[0] = q = 0
    for t in range(1, W):
        while q > 0 and x[t] != x[q]:
            q = f[q - 1]
        if x[t] == x[q]:
            q += 1
        f[t] = q
    return W - q


@njit(cache=True)
def _bola(i, e, L, bola):
    """Põe em bola os sítios cuja decisão enxerga i, os que têm com ele um sítio em comum nas vizinhanças fechadas, por dentro
    do substrato, e devolve quantos são (até 25)."""
    r, c = i // L, i % L
    dentro = 1 < r < L - 2 and 1 < c < L - 2
    perto = 0                                 # um bit por casa do quadrado de 5 x 5 em torno de i
    for a in range(-1, 2):
        for d in range(-1, 2):
            if e[i + a * L + d if dentro else _volta(r + a, L) * L + _volta(c + d, L)] < BURACO:
                perto |= 7399 << (5 * a + d + 6)          # 7399: um bloco de 3 x 3
    n = 0
    for z in range(25):
        if perto >> z & 1:
            a, d = z // 5 - 2, z % 5 - 2
            v = i + a * L + d if dentro else _volta(r + a, L) * L + _volta(c + d, L)
            if e[v] < BURACO:
                bola[n] = v
                n += 1
    return n


@njit(cache=True)
def _registra(i, q, t, e, L, base, tinta, num, G, bola):
    """Um sítio que mudou pela primeira vez na época: o ativo de número q, num grupo só dele, unido em seguida aos grupos das
    decisões que o enxergam. O grupo perde a referência que tinha, porque ganhou um sítio."""
    ativos, pai, prox, cauda, tam, per, toque, t_ref, prazo = G
    num[i], ativos[q], pai[q], prox[q], cauda[q] = q, i, q, -1, q
    tam[q], per[q], toque[q], t_ref[q] = 1, 0, -1, -1
    for z in range(_bola(i, e, L, bola)):
        v = bola[z]
        if tinta[v] >= base:
            x, y = _raiz(pai, tinta[v] - base), _raiz(pai, q)
            if x != y:
                if tam[x] < tam[y]:
                    x, y = y, x
                pai[y], prox[cauda[x]], cauda[x] = x, y, cauda[y]
                tam[x] += tam[y]
                toque[x] = max(toque[x], toque[y])
        tinta[v] = base + q
    g = _raiz(pai, q)
    per[g], t_ref[g], prazo[g] = 0, -1, t + 4 + tam[g] // 64


@njit(cache=True)
def _adianta(sitios, ini, fim, passos, e, L, b, trocas, n0):
    """Adianta de tantos passos um grupo guardado, sitios[ini:fim], de que nenhuma outra decisão depende. Põe as trocas do
    último passo em trocas, a partir de n0. Devolve onde elas terminam e quanto mudou o número de cooperadores."""
    n, soma = n0, 0
    for _ in range(passos):
        n = n0
        for x in range(ini, fim):
            i = sitios[x]
            r, c = i // L, i % L
            if _coopera(i, e, L, b, 0 < r < L - 1 and 0 < c < L - 1) == (e[i] >= DESERTA):
                trocas[n] = i
                n += 1
                soma += 1 if e[i] >= DESERTA else -1
        _troca(trocas, n0, n, e, L)
    return n, soma


@njit(cache=True)
def _bolsoes(e, marca, selo, L, b, sitios, grupo, n_s, n_g, linha, mudaram, n_mud, novos, janela):
    """Segue só os n_g grupos que não voltaram (n_s sítios), com os outros parados, o que não muda nada para eles, porque
    nenhuma decisão enxerga dois grupos. Em janelas que dobram até a maior, procura o período de cada sítio, aplica o critério
    por sítio a cada grupo e larga os que o cumprem. linha: a posição do sítio em sitios; -1 em quem não mudou na época, e -2
    em quem está num grupo já decidido. Devolve (0, passos, maior mínimo múltiplo comum) se todos cumprem, (n, passos, 0) se n
    deles não cumprem, e (-1, passos, 0) se muda um sítio que não mudava, caso em que nada disso vale. Estraga e e as listas.
    selo: o primeiro que marca ainda não usou; são negativos, para não repetir os de _dinamica."""
    total, W, maior, faltam = 0, JANELA_MIN, 1, n_g
    mmc, bola = np.ones(L * L, np.int32), np.empty(25, np.int32)
    while W <= janela and n_s * (W // 8) <= 1 << 27:
        serie = np.zeros((n_s, W // 8), np.uint8)
        for t in range(W):
            for q in range(n_s):
                if e[sitios[q]] < DESERTA:
                    serie[q, t >> 3] |= np.uint8(1 << (t & 7))
            if t == W - 1:
                break
            n_nov = _proximas(mudaram, n_mud, e, marca, selo - total, L, b, novos)
            total += 1
            n_mud = 0
            for q in range(n_nov):
                i = novos[q]
                if linha[i] == -1:
                    return -1, total, 0
                if linha[i] >= 0:             # um sítio de grupo parado (-2) só mudaria por estar parado: fica de fora
                    novos[n_mud] = i
                    n_mud += 1
            _troca(novos, 0, n_mud, e, L)
            mudaram, novos = novos, mudaram
        x, f, pior = np.empty(W, np.uint8), np.empty(W, np.int32), np.ones(n_g, np.int32)
        for q in range(n_s):
            g = grupo[q]
            if pior[g] >= W:
                continue
            for t in range(W):
                x[t] = serie[q, t >> 3] >> (t & 7) & 1
            P = _menor_periodo(x, W, f)
            for z in range(_bola(sitios[q], e, L, bola)):
                v = bola[z]
                mmc[v] = min(_mmc(np.int64(mmc[v]), np.int64(P)), W)
                pior[g] = max(pior[g], mmc[v])
        # larga os grupos decididos; os outros seguem para uma janela maior
        faltam = fica = 0
        for g in range(n_g):
            if pior[g] < W:
                maior = max(maior, pior[g])
            else:
                faltam += 1
        for q in range(n_s):
            i = sitios[q]
            for z in range(_bola(i, e, L, bola)):
                mmc[bola[z]] = 1
            if pior[grupo[q]] < W:
                linha[i] = -2
            else:
                sitios[fica], grupo[fica], linha[i] = i, grupo[q], fica
                fica += 1
        n_s, n_nov = fica, 0
        for q in range(n_mud):
            if linha[mudaram[q]] >= 0:
                mudaram[n_nov] = mudaram[q]
                n_nov += 1
        n_mud = n_nov
        if n_s == 0:
            return 0, total, maior
        W *= 2
    return faltam if total else -1, total, 0


@njit(cache=True)
def _dinamica(buraco, ext, L, b, lado, t_max, epoca):
    """Devolve (desfecho, cooperadores no passo da decisão, passo, alcance máximo, passo em que ele cresceu pela última vez,
    passo em que um sítio cooperou pela primeira vez por último, como decidiu, grupos que ainda mudam, maior período, sítios
    nos grupos que não voltaram).
    desfecho: 0 ancorou, 1 alcançou a borda, 2 indecisa.
    como: 0 alcance, extinção ou teto; 1 a rede inteira repetiu um estado; 2 todos os grupos voltaram; 3 os grupos voltaram, e
    os bolsões cumprem o critério por sítio.
    epoca = 0: o critério do motor, a repetição da rede inteira. epoca < 0: nenhum, só o alcance ou o teto. epoca > 0: os ciclos
    locais. Os sítios que mudam são agrupados por épocas, a primeira com esse número de passos, e as outras com 1/8 do tempo
    decorrido; cada uma esquece quem só mudou antes. Um grupo que volta a um estado seu é guardado com o período e sai da conta;
    se um sítio novo o toca, é adiantado até o passo certo e retomado. O custo é o da parte da colônia que ainda não se
    repete."""
    n = L * L
    alvo = L // 2 - 1
    local = epoca > 0
    e = np.empty(n, np.int8)
    for i in range(n):
        e[i] = BURACO if buraco[i] else DESERTA
    marca = np.zeros(n, np.int32)
    visto = np.zeros(n, np.bool_)             # já cooperou alguma vez
    mudaram, novos = np.empty(n, np.int32), np.empty(n, np.int32)
    n_nov = n_c = e_max = t_e = t_novo = 0
    centro, h = L // 2, lado // 2
    for r in range(centro - h, centro + h + 1):
        for c in range(centro - h, centro + h + 1):
            if not buraco[r * L + c]:
                novos[n_nov] = r * L + c
                n_nov += 1
    # repetição da rede inteira: assinaturas de 128 bits numa tabela de dispersão
    h1 = h2 = np.uint64(0)
    n_v = t_max + 1 if epoca == 0 else 1
    vistos1, vistos2 = np.empty(n_v, np.uint64), np.empty(n_v, np.uint64)
    cab = 1
    while cab < 4 * n_v:
        cab *= 2
    casa = np.full(cab, -1, np.int32)
    # ciclos locais. tinta e num são por sítio; os vetores de G, por ativo da época, e os por grupo são lidos na raiz dele
    m = n if local else 1
    tinta = np.zeros(m, np.int32)             # base + q do último ativo que a decisão enxerga; -1 - g num grupo guardado
    num = np.full(m, -1, np.int32)            # número do ativo na época; -1 em quem não mudou; -2 - g num grupo guardado
    m = n // 2 + 100000 if local else 1
    ativos, pai, prox = np.empty(m, np.int32), np.empty(m, np.int32), np.empty(m, np.int32)
    cauda, tam, per = np.empty(m, np.int32), np.empty(m, np.int32), np.empty(m, np.int32)
    toque, t_ref, prazo = np.empty(m, np.int32), np.empty(m, np.int32), np.empty(m, np.int32)
    G = (ativos, pai, prox, cauda, tam, per, toque, t_ref, prazo)
    ref, dif, tocados, trocas = np.empty(m, np.bool_), np.empty(m, np.int32), np.empty(m, np.int32), np.empty(m, np.int32)
    # grupos guardados: os sítios de cada um, em guarda[g_ini[g]:g_fim[g]], o período e o passo em que foi guardado (-1: não vale)
    guarda = np.empty(m, np.int32)
    m_g = m // 4 + 1
    g_ini, g_fim, g_per, g_t = np.empty(m_g, np.int32), np.empty(m_g, np.int32), np.empty(m_g, np.int32), np.empty(m_g, np.int32)
    bola, outra = np.empty(25, np.int32), np.empty(25, np.int32)
    base, n_at, t_at, n_guard, pend, massa, comeco, inicio = 1, 0, 0, 0, 0, 0, 0, epoca
    tenta, selo = JANELA_MIN // 8, -1
    for t in range(t_max + 1):
        if local and t == inicio:             # nova época
            for q in range(n_at):
                if num[ativos[q]] == q:
                    num[ativos[q]] = -1
            base += n_at
            n_at, t_at, comeco, inicio = 0, t, t, t + max(epoca, t // 8)
            if n_guard and (2 * g_fim[n_guard - 1] > len(guarda) or 2 * n_guard > len(g_ini)):
                x = y = 0                     # aperta a guarda: larga os grupos que já saíram dela e renumera os outros
                for g in range(n_guard):
                    if g_t[g] >= 0:
                        r, x0 = y, x
                        for z in range(g_ini[g], g_fim[g]):
                            guarda[x], num[guarda[z]] = guarda[z], -2 - r
                            for c in range(_bola(guarda[x], e, L, bola)):
                                tinta[bola[c]] = -1 - r
                            x += 1
                        g_ini[r], g_fim[r], g_per[r], g_t[r] = x0, x, g_per[g], g_t[g]
                        y += 1
                n_guard = y
        if local:                             # um sítio de grupo guardado só mudaria por estar parado: fica de fora
            z = 0
            for q in range(n_nov):
                if num[novos[q]] > -2:
                    novos[z] = novos[q]
                    z += 1
            n_nov = z
        # as mudanças do passo t (em t = 0, a colônia inicial)
        n_toc = n_ac = 0
        for q in range(n_nov):
            i = novos[q]
            coopera = e[i] >= DESERTA         # o estado novo é o contrário do atual
            n_c += 1 if coopera else -1
            if coopera and not visto[i]:
                visto[i], t_novo = True, t
                if ext[i] > e_max:
                    e_max, t_e = ext[i], t
            if not local:
                if epoca == 0:
                    h1 ^= _sorteio_fixo(i)
                    h2 ^= _sorteio_fixo(i + n)
                continue
            if num[i] < 0:                    # sítio novo na época: acorda os grupos guardados que ele toca e entra na conta
                for z in range(_bola(i, e, L, bola)):
                    if tinta[bola[z]] < 0:
                        g = -1 - tinta[bola[z]]
                        passos = (t - g_t[g]) % g_per[g]
                        n_ac, soma = _adianta(guarda, g_ini[g], g_fim[g], passos if passos else g_per[g], e, L, b, trocas, n_ac)
                        n_c += soma
                        g_t[g] = -1
                        if n_at + g_fim[g] - g_ini[g] >= m:
                            raise MemoryError('sítios demais numa época')
                        for x in range(g_ini[g], g_fim[g]):
                            _registra(guarda[x], n_at, t, e, L, base, tinta, num, G, outra)
                            n_at += 1
                _registra(i, n_at, t, e, L, base, tinta, num, G, bola)
                n_at += 1
                t_at = t
                if n_at >= m:
                    raise MemoryError('sítios demais numa época')
            j = num[i]
            g = _raiz(pai, j)
            if t_ref[g] >= 0 and per[g] == 0:
                dif[g] += 1 if coopera != ref[j] else -1
            if toque[g] != t:
                toque[g] = t
                tocados[n_toc] = g
                n_toc += 1
        _troca(novos, 0, n_nov, e, L)
        for q in range(n_ac):                 # as trocas dos grupos acordados já foram feitas
            novos[n_nov] = trocas[q]
            n_nov += 1
        mudaram, novos, n_mud = novos, mudaram, n_nov
        fim = -1
        if t and e_max >= alvo:
            fim = 1
        elif t and n_c == 0:
            return 0, 0, t, e_max, t_e, t_novo, 0, 0, 0, 0
        elif epoca == 0:
            z = np.int64(h1 & np.uint64(cab - 1))
            while casa[z] >= 0:
                if vistos1[casa[z]] == h1 and vistos2[casa[z]] == h2:
                    return 0, n_c, t, e_max, t_e, t_novo, 1, 0, 0, 0
                z = (z + 1) & (cab - 1)
            casa[z], vistos1[t], vistos2[t] = t, h1, h2
        como = passos = maior = n_g = 0
        if local and fim < 0:
            # um grupo que não mudou neste passo não muda mais; dos que mudaram, guarda os que voltaram
            pend = massa = 0
            guardou = False
            for q in range(n_toc):
                g = _raiz(pai, tocados[q])
                if per[g] == 0 and t_ref[g] >= 0 and dif[g] == 0:
                    per[g] = t - t_ref[g]
                    z = g_fim[n_guard - 1] if n_guard else 0
                    if per[g] <= GUARDA_MAX // tam[g] and z + tam[g] <= len(guarda) and n_guard < len(g_ini):
                        g_ini[n_guard], x = z, g
                        while x >= 0:
                            guarda[z], num[ativos[x]] = ativos[x], -2 - n_guard
                            for y in range(_bola(ativos[x], e, L, bola)):
                                tinta[bola[y]] = -1 - n_guard
                            z += 1
                            x = prox[x]
                        g_fim[n_guard], g_per[n_guard], g_t[n_guard] = z, per[g], t
                        n_guard += 1
                        toque[g] = -2 - t
                        guardou = True
                if per[g] == 0:
                    if toque[g] == t:         # conta cada grupo uma vez
                        toque[g] = -2 - t
                        pend += 1
                        massa += tam[g]
                    if t >= prazo[g]:         # a primeira referência, ou outra, em tempos que dobram (algoritmo de Brent)
                        x = g
                        while x >= 0:
                            ref[x] = e[ativos[x]] < DESERTA
                            x = prox[x]
                        dif[g] = 0
                        prazo[g] = t + (16 if t_ref[g] < 0 else 2 * (t - t_ref[g]))
                        t_ref[g] = t
                elif toque[g] == t:           # voltou, mas é grande demais para guardar
                    toque[g] = -2 - t
                    n_g += 1
                    maior = max(maior, per[g])
            if guardou:
                z = 0
                for q in range(n_mud):
                    if num[mudaram[q]] > -2:
                        mudaram[z] = mudaram[q]
                        z += 1
                n_mud = z
            if pend == 0:
                fim, como = 0, 2
            elif t == inicio - 1 and t >= tenta and t_at <= t - (inicio - comeco) // 4:
                # fim de época, sem ativo novo há um quarto dela: segue só os grupos que não voltaram
                linha, lista = np.empty(n, np.int32), np.empty(n, np.int32)
                for i in range(n):
                    linha[i] = -2 if num[i] <= -2 else -1
                n_s = n_p = 0
                for q in range(n_at):
                    if num[ativos[q]] == q:
                        g = _raiz(pai, q)
                        linha[ativos[q]] = -2
                        if per[g] == 0 and toque[g] == -2 - t:
                            if prazo[g] >= 0:             # numera os grupos que faltam: -1, -2...
                                n_p += 1
                                prazo[g] = -n_p
                            tocados[n_s], cauda[n_s] = ativos[q], -prazo[g] - 1
                            linha[ativos[q]] = n_s
                            n_s += 1
                n_nov = 0
                for q in range(n_mud):
                    if linha[mudaram[q]] >= 0:
                        lista[n_nov] = mudaram[q]
                        n_nov += 1
                janela = JANELA_MIN
                while janela < JANELA_MAX and janela < 8 * t:
                    janela *= 2
                faltam, passos, p_max = _bolsoes(e.copy(), marca, selo, L, b, tocados, cauda, n_s, n_p, linha, lista, n_nov,
                                                 np.empty(n, np.int32), janela)
                selo -= passos
                if faltam == 0:
                    fim, como, n_g, maior = 0, 3, n_g + pend, max(maior, p_max)
                elif faltam > 0 and t + passos >= t_max:  # a frente não andou até ali, mas não há prova de que parou
                    fim, pend = 2, faltam
                else:                                     # tenta de novo depois; a época acaba aqui, e os grupos se refazem
                    tenta, passos = max(2 * t, t + passos + 1), 0
        if fim < 0 and t == t_max:
            fim = 2
        if fim >= 0:                          # adianta os grupos guardados até o passo t, para contar os cooperadores
            for g in range(n_guard):
                if g_t[g] >= 0:
                    n_ac, soma = _adianta(guarda, g_ini[g], g_fim[g], (t - g_t[g]) % g_per[g], e, L, b, trocas, 0)
                    n_c += soma
                    n_g += 1
                    maior = max(maior, g_per[g])
            if fim == 2:
                return 2, n_c, t + passos, e_max, t_e, t_novo, 0, pend, 0, massa
            return fim, n_c, t + passos, e_max, t_e, t_novo, como, n_g if fim == 0 else 0, maior if fim == 0 else 0, 0
        n_nov = _proximas(mudaram, n_mud, e, marca, t + 1, L, b, novos)
    return 2, n_c, t_max, e_max, t_e, t_novo, 0, 0, 0, 0


def substrato(L, p, s):
    """O substrato da semente s, como em engine_v2.py: buracos por sítio (vetor de L * L)."""
    np.random.seed(SEMENTE_BASE + s)
    buraco = np.zeros(L * L, np.bool_)
    if p > 0:
        buraco[np.random.choice(L * L, int(round(L * L * p)), replace=False)] = True
    return buraco


def _realiza(buraco, n_aglomerado, ext, L, b, t_max, epoca):
    alc, n_c, t, e_max, t_e, t_novo, como, n_g, per, massa = _dinamica(buraco, ext, L, b, LADO, t_max, epoca)
    return dict(alc=alc, frac=round(n_c / n_aglomerado, 6), t=t, ext=int(e_max), t_ext=t_e, t_novo=t_novo, como=como,
                grupos=n_g, periodo=int(per), pendentes=int(massa))


def realizacao(L, p, s, b, t_max, epoca=EPOCA):
    """Uma realização do protocolo de invasão. Com epoca = 0, dá o mesmo desfecho, território e instante que
    varredura_limiar_dinamico.uma_rodada; com o valor padrão, decide por ciclos locais."""
    buraco = substrato(L, p, s)
    return _realiza(buraco, *alcances(buraco, L, LADO), L, b, t_max, epoca)


def compila():
    """Compila uma vez, antes de abrir os processos."""
    realizacao(51, 0.3, 0, 1.07, 50, 0)
    realizacao(201, 0.16, 1, 1.633, 9000)


# ----------------------------------------------------------------------------- conferência com as realizações já gravadas
AQUI = os.path.dirname(os.path.abspath(__file__))
GRAVADAS = os.path.join(AQUI, 'limiar_dinamico_v3_moore1_eps1e-05_n09')
INDECISAS = os.path.join(AQUI, 'diagnostico_indecisos_moore1_eps1e-05_n09', 'indecisos_T20000.jsonl')
PASTA = os.path.join(AQUI, 'resultados_verificacao')
NOMES = ('ancora', 'alcança', 'indecisa')


def _virgula(x):
    return f'{x:g}'.replace('.', ',')


def _confere_ponto(a):
    """Um ponto (b, L, p) gravado, refeito com o critério do motor (x) e com os ciclos locais (y). Com os dois, quem alcança tem
    de alcançar no mesmo passo e com o mesmo território, e o alcance máximo e o último sítio conquistado têm de ser os mesmos."""
    b, L, p, alc, frac, t, teto = a
    ruins, pares, seg = [], collections.Counter(), [0.0, 0.0]
    for s in range(len(alc)):
        buraco = substrato(L, p, s)
        n_aglomerado, ext = alcances(buraco, L, LADO)
        t0 = time.perf_counter()
        x = _realiza(buraco, n_aglomerado, ext, L, b, teto, 0)
        t1 = time.perf_counter()
        y = _realiza(buraco, n_aglomerado, ext, L, b, teto, EPOCA)
        seg[0] += t1 - t0
        seg[1] += time.perf_counter() - t1
        gravada = (alc[s], frac[s], t[s])
        if (x['alc'], x['frac'], x['t']) != gravada:
            ruins.append(('motor', b, L, p, s, gravada, (x['alc'], x['frac'], x['t'])))
        contra = {x['alc'], y['alc']} == {0, 1} or (1 in (x['alc'], y['alc']) and x['alc'] == y['alc'] and
                                                    (x['frac'], x['t']) != (y['frac'], y['t']))
        if contra or (2 not in (x['alc'], y['alc']) and any(x[c] != y[c] for c in ('ext', 't_ext', 't_novo'))):
            ruins.append(('ciclos locais', b, L, p, s, x, y))
        pares[(alc[s], y['alc'])] += 1
    return L, b, len(alc), ruins, pares, seg


def validar(lados, n_proc):
    pontos = []
    for arquivo in sorted(glob.glob(os.path.join(GRAVADAS, 'resultados_b*.json'))):
        d = json.load(open(arquivo, encoding='utf-8'))
        b = float(os.path.basename(arquivo)[len('resultados_b'):-len('.json')])
        pontos += [(b, v['L'], v['p'], v['alc'], v['frac'], v['t'], d['_meta']['t_max'])
                   for k, v in d.items() if k.startswith('L') and v['L'] in lados]
    pontos.sort(key=lambda a: -a[1])
    print(f'{len(pontos)} pontos gravados, {sum(len(a[3]) for a in pontos)} realizações, {n_proc} processos', flush=True)
    compila()
    ruins, feitas, pares, seg, ini = [], collections.Counter(), collections.defaultdict(collections.Counter), {}, time.time()
    with ProcessPoolExecutor(n_proc) as ex:
        for i, (L, b, n, r, c, g) in enumerate(ex.map(_confere_ponto, pontos), 1):
            ruins += r
            feitas[(L, b)] += n
            pares[(L, b)] += c
            seg[L] = [x + y for x, y in zip(seg.get(L, [0, 0]), g)]
            if i % 20 == 0 or i == len(pontos):
                print(f'  {i} de {len(pontos)} pontos em {(time.time() - ini) / 60:.1f} min', flush=True)
    linhas = ['As realizações gravadas da varredura fina, refeitas por dinamica_local.py (teto de 3000 passos).',
              'Iguais: com o critério do motor, a repetição da rede inteira, desfecho, território e instante iguais aos '
              'gravados.', 'Contrárias: com os ciclos locais, desfecho oposto, ou outro território ou instante num alcance, ou '
              'outro alcance máximo.', 'As indecisas são as gravadas, e o seu desfecho, o dos ciclos locais, no mesmo teto.',
              '    L       b   realizações    iguais   contrárias   indecisas: gravadas   ancoram   alcançam   seguem']
    larg = (14, 10, 13, 23, 10, 11, 9)
    tot = np.zeros(len(larg), int)
    for (L, b) in sorted(feitas):
        c, r = pares[(L, b)], collections.Counter(r[0] for r in ruins if (r[2], r[1]) == (L, b))
        v = [feitas[(L, b)], feitas[(L, b)] - r['motor'], r['ciclos locais'], c[(2, 0)] + c[(2, 1)] + c[(2, 2)], c[(2, 0)],
             c[(2, 1)], c[(2, 2)]]
        tot += v
        linhas.append(f'{L:5d}{_virgula(b):>8s}' + ''.join(f'{x:{w}d}' for x, w in zip(v, larg)))
    linhas.append('todos        ' + ''.join(f'{x:{w}d}' for x, w in zip(tot, larg)))
    so_motor = sum(c[(0, 2)] + c[(1, 2)] for c in pares.values())
    linhas.append(f'decididas pelo motor que os ciclos locais ainda não decidem nesse teto: {so_motor}')
    linhas += [f'  DIFERENTE ({r[0]}): b = {r[1]}, L = {r[2]}, p = {r[3]}, s = {r[4]}: {r[5]} e {r[6]}' for r in ruins]
    linhas.append('HÁ DIFERENÇAS: mande esta saída' if ruins else 'AS REALIZAÇÕES CONFEREM')
    _entrega('dinamica_local_validacao.txt', linhas)
    print('tempo de processador, em segundos, com o critério do motor e com os ciclos locais: ' +
          '; '.join(f'L = {L}: {a:.0f} e {c:.0f}' for L, (a, c) in sorted(seg.items())))


def _confere_indecisa(a):
    """Uma indecisa do motor: decidida por ciclos locais e, se ancorou, seguida por mais passos sem nenhum critério de parada
    além do alcance da borda. A frente e o conjunto dos sítios já conquistados não podem mudar."""
    r, teto, mais = a
    buraco = substrato(r['L'], r['p'], r['s'])
    n_aglomerado, ext = alcances(buraco, r['L'], LADO)
    t0 = time.perf_counter()
    y = _realiza(buraco, n_aglomerado, ext, r['L'], r['b'], teto, EPOCA)
    seg = time.perf_counter() - t0
    parada = None
    if y['alc'] == 0 and mais:
        z = _realiza(buraco, n_aglomerado, ext, r['L'], r['b'], y['t'] + mais, -1)
        parada = z['alc'] == 2 and all(z[c] == y[c] for c in ('ext', 't_ext', 't_novo'))
    return r, y, seg, parada


def indecisas(n_proc, mais, lados=()):
    """As realizações com L <= 401 que o motor não decidiu em 3000 passos e que diagnostico_indecisos.py seguiu até 20 000."""
    teto = 100000
    R = [json.loads(x) for x in open(INDECISAS, encoding='utf-8') if x.strip()]
    R = [r for r in R if not lados or r['L'] in lados]
    print(f'{len(R)} realizações, {n_proc} processos', flush=True)
    compila()
    S, ini = [], time.time()
    with ProcessPoolExecutor(n_proc) as ex:
        for i, x in enumerate(ex.map(_confere_indecisa, [(r, teto, mais) for r in R]), 1):
            S.append(x)
            if i % 20 == 0 or i == len(R):
                print(f'  {i} de {len(R)} em {(time.time() - ini) / 60:.1f} min', flush=True)
    antes = {'ciclo': 0, 'alcancou': 1, 'indeciso': 2}
    linhas = ['As realizações que o motor não decidiu em 3000 passos e que diagnostico_indecisos.py seguiu até 20 000 (L <= 401).',
              f'Antes: o desfecho com o motor. Agora: o de dinamica_local.py, por ciclos locais, com teto de {teto} passos.',
              '    L       b   realizações   antes: ancoram  alcançam  indecisas   agora: ancoram  alcançam  indecisas   '
              'contrários']
    for k in sorted({(r['L'], r['b']) for r, *_ in S}) + [None]:
        c = [(antes[r['res']], y['alc']) for r, y, *_ in S if k in (None, (r['L'], r['b']))]
        n = collections.Counter(a for a, _ in c), collections.Counter(d for _, d in c)
        contr = sum({a, d} == {0, 1} for a, d in c)
        linhas.append((f'{k[0]:5d}{_virgula(k[1]):>8s}' if k else 'todas        ') + f'{len(c):14d}' +
                      f'{n[0][0]:17d}{n[0][1]:10d}{n[0][2]:11d}{n[1][0]:17d}{n[1][1]:10d}{n[1][2]:11d}{contr:13d}')
    for r, y, *_ in S:
        if y['alc'] == 2:
            linhas.append(f"  segue indecisa: b = {r['b']}, L = {r['L']}, p = {r['p']}, s = {r['s']}: {y}")
    paradas = [p for *_, p in S if p is not None]
    if paradas:
        linhas.append(f'Ancoradas seguidas por mais {mais} passos, sem critério de parada: a frente não andou, nem houve sítio '
                      f'novo, em {sum(paradas)} de {len(paradas)}')
    ok = contr == 0 and all(paradas)
    linhas.append('AS REALIZAÇÕES CONFEREM' if ok else 'HÁ DIFERENÇAS: mande esta saída')
    _entrega('dinamica_local_indecisas.txt', linhas)
    print(f"tempo de processador: {sum(g for _, _, g, _ in S):.0f} s; o motor, até 20 000 passos: {sum(r['seg'] for r in R):.0f} s")


def _entrega(nome, linhas):
    print('\n'.join(linhas))
    os.makedirs(PASTA, exist_ok=True)
    with open(os.path.join(PASTA, nome), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(linhas) + '\n')
    print(f'  [gravado] resultados_verificacao/{nome}')


def main():
    a = argparse.ArgumentParser(description='A invasão determinística atualizada só onde algo mudou, com a decisão por ciclos '
                                            'locais (ver o começo do arquivo).')
    a.add_argument('--validar', type=int, nargs='+', metavar='L', help='lados a conferir, entre 51, 101, 201 e 401')
    a.add_argument('--indecisas', action='store_true', help='refaz as 282 que diagnostico_indecisos.py seguiu até 20 000 passos')
    a.add_argument('--mais', type=int, default=20000, help='passos a seguir depois da decisão, em --indecisas (20000)')
    a.add_argument('--uma', type=float, nargs=4, metavar=('b', 'L', 'p', 's'), help='uma realização, com s >= 400')
    a.add_argument('--teto', type=int, default=100000, help='teto de passos de --uma (100000)')
    a.add_argument('--processos', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = a.parse_args()
    if a.validar:
        validar(set(a.validar), a.processos)
    if a.indecisas:
        indecisas(a.processos, a.mais)
    if a.uma:
        b, L, p, s = a.uma[0], int(a.uma[1]), a.uma[2], int(a.uma[3])
        if s < 400:
            sys.exit('As sementes de 0 a 399 são as das realizações gravadas; use 400 ou mais.')
        compila()
        ini = time.time()
        y = realizacao(L, p, s, b, a.teto)
        print(f"{NOMES[y['alc']]} no passo {y['t']}, em {time.time() - ini:.1f} s: {y}")
    if not (a.validar or a.indecisas or a.uma):
        sys.exit('Escolha --validar, --indecisas ou --uma (python dinamica_local.py --help).')


if __name__ == '__main__':
    main()
