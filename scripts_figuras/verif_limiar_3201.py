"""
verif_limiar_3201.py — refaz com outro programa as 2400 realizações de b = 1,07 em L = 3201 (Parte D do Teste 5),
em que se apoia o resultado principal da Seção 5.1, e compara cada uma com a gravada (Tabela 3.2).

Não usa engine_v2.py nem rodada_janela.py. As definições são as mesmas, as do Capítulo 3; o cálculo é outro:
  substrato    o mesmo sorteio do NumPy, com a semente 2000 + s, porque a rede tem de ser a mesma;
  atualização  em cada passo, só os sítios a até duas casas dos que mudaram no passo anterior. Os outros veem as mesmas
               estratégias do passo anterior e, por isso, repetem a decisão;
  decisão      a regra da razão crítica (Apêndice A), sem calcular ganhos: com k o maior número de vizinhos cooperadores
               entre os cooperadores da vizinhança fechada do sítio, e m o mesmo entre os desertores, ele coopera se e só
               se k > b m;
  ciclo        a repetição de um estado é detectada por uma assinatura de 128 bits, atualizada só com os sítios que mudam;
  alcance      o critério do texto, max(|X|, |Y|) >= L/2 - 1 nas coordenadas desembrulhadas, refeito aqui por outra
               busca em largura.
O programa foi escrito com o Claude Opus 5.6, e o motor, com o Claude Opus 5.5: a conferência é entre dois algoritmos,
e não entre dois autores.

    python verif_limiar_3201.py                 # as 2400 realizações: 10 a 20 min com 15 processos
    python verif_limiar_3201.py --conferir      # um minuto: as três primeiras sementes de cada p; não grava nada
    python verif_limiar_3201.py --processos 8   # combina com as opções acima

Retomável: Ctrl+C e o mesmo comando continua de onde parou. Lê teste5_moore1_eps1e-05_n09/resultados.jsonl e não o altera.
Grava em resultados_verificacao: verif_limiar_3201.jsonl (uma linha por realização refeita: p, s, desfecho, território e
instante; desfecho 0 ancorou, 1 alcançou, 2 indecisa) e verif_limiar_3201.txt (a tabela).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
GRAVADAS = os.path.join(AQUI, 'teste5_moore1_eps1e-05_n09', 'resultados.jsonl')
PASTA = os.path.join(AQUI, 'resultados_verificacao')
REFEITAS = os.path.join(PASTA, 'verif_limiar_3201.jsonl')
TABELA = os.path.join(PASTA, 'verif_limiar_3201.txt')
B, L_GRANDE, LADO, SEMENTE_BASE = 1.07, 3201, 9, 2000
C, D, BURACO = 0, 1, 2


@njit(cache=True)
def _volta(i, L):
    """Índice de linha ou coluna na rede periódica (i sai da rede por no máximo duas casas)."""
    return i + L if i < 0 else (i - L if i >= L else i)


@njit(cache=True)
def _aglomerado(buraco, L, lado):
    """Busca em largura a partir da colônia inicial. Devolve o número de sítios do aglomerado e a borda: os sítios com
    max(|X|, |Y|) >= L/2 - 1, com X e Y somados ao longo do caminho mais curto."""
    n = L * L
    centro, h, alvo = L // 2, lado // 2, L // 2 - 1
    x, y = np.zeros(n, np.int16), np.zeros(n, np.int16)
    visto, borda = np.zeros(n, np.bool_), np.zeros(n, np.bool_)
    fila = np.empty(n, np.int32)
    fim = 0
    for r in range(centro - h, centro + h + 1):
        for c in range(centro - h, centro + h + 1):
            i = r * L + c
            if not buraco[i]:
                visto[i] = True
                x[i], y[i] = c - centro, r - centro
                fila[fim] = i
                fim += 1
    ini = 0
    while ini < fim:
        i = fila[ini]
        ini += 1
        r, c = i // L, i % L
        if max(abs(x[i]), abs(y[i])) >= alvo:
            borda[i] = True
        for a in range(-1, 2):
            for d in range(-1, 2):
                j = _volta(r + a, L) * L + _volta(c + d, L)
                if not visto[j] and not buraco[j]:
                    visto[j] = True
                    x[j], y[j] = x[i] + d, y[i] + a
                    fila[fim] = j
                    fim += 1
    return fim, borda


@njit(cache=True)
def _sorteio_fixo(i):
    """Número de 64 bits fixo para cada i (splitmix64): a assinatura de um estado é o ou-exclusivo dos números dos
    seus cooperadores."""
    z = np.uint64(i) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _dinamica(buraco, borda, L, b, lado, t_max):
    """Devolve (desfecho, cooperadores no instante da decisão, instante)."""
    n = L * L
    s = np.empty(n, np.int8)
    for i in range(n):
        s[i] = BURACO if buraco[i] else D
    k = np.zeros(n, np.int8)                  # vizinhos cooperadores de cada sítio
    marca = np.zeros(n, np.int32)             # último passo em que o sítio entrou na lista
    mudaram, lista, novos = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32)
    n_mud = n_c = 0
    h1 = h2 = np.uint64(0)
    centro, h = L // 2, lado // 2
    for r in range(centro - h, centro + h + 1):
        for c in range(centro - h, centro + h + 1):
            if not buraco[r * L + c]:
                novos[n_mud] = r * L + c
                n_mud += 1
    vistos1, vistos2 = np.empty(t_max + 1, np.uint64), np.empty(t_max + 1, np.uint64)
    cab = 1
    while cab < 4 * (t_max + 1):
        cab *= 2
    casa = np.full(cab, -1, np.int32)         # tabela de dispersão das assinaturas já vistas
    for t in range(t_max + 1):
        # aplica as mudanças do passo t (em t = 0, a colônia inicial)
        alcancou = False
        for q in range(n_mud):
            i = novos[q]
            r, c = i // L, i % L
            passo = 1 if s[i] == D else -1
            s[i] = C if passo == 1 else D
            n_c += passo
            if passo == 1 and borda[i]:
                alcancou = True
            h1 ^= _sorteio_fixo(i)
            h2 ^= _sorteio_fixo(i + n)
            for a in range(-1, 2):
                for d in range(-1, 2):
                    if a or d:
                        k[_volta(r + a, L) * L + _volta(c + d, L)] += passo
        mudaram, novos = novos, mudaram
        if t and alcancou:
            return 1, n_c, t
        if t and n_c == 0:
            return 0, 0, t
        e = np.int64(h1 & np.uint64(cab - 1))
        while casa[e] >= 0:
            if vistos1[casa[e]] == h1 and vistos2[casa[e]] == h2:
                return 0, n_c, t
            e = (e + 1) & (cab - 1)
        casa[e], vistos1[t], vistos2[t] = t, h1, h2
        if t == t_max:
            break
        # os sítios que podem mudar no passo t + 1
        n_lista = 0
        for q in range(n_mud):
            r, c = mudaram[q] // L, mudaram[q] % L
            for a in range(-2, 3):
                for d in range(-2, 3):
                    j = _volta(r + a, L) * L + _volta(c + d, L)
                    if s[j] != BURACO and marca[j] != t + 1:
                        marca[j] = t + 1
                        lista[n_lista] = j
                        n_lista += 1
        n_mud = 0
        for q in range(n_lista):
            i = lista[q]
            r, c = i // L, i % L
            k_c = m_d = -1
            for a in range(-1, 2):
                for d in range(-1, 2):
                    j = _volta(r + a, L) * L + _volta(c + d, L)
                    if s[j] == C:
                        k_c = max(k_c, k[j])
                    elif s[j] == D:
                        m_d = max(m_d, k[j])
            # sem cooperador à vista, deserta; sem desertor, coopera; com os dois, m_d >= 1 e vale a razão crítica
            novo = D if k_c < 0 else (C if m_d < 0 or k_c > b * m_d else D)
            if novo != s[i]:
                novos[n_mud] = i
                n_mud += 1
    return 2, n_c, t_max


def refaz(L, p, s, b, t_max):
    """Uma realização: (desfecho, território, instante), como no Teste 5."""
    np.random.seed(SEMENTE_BASE + s)
    buraco = np.zeros(L * L, np.bool_)
    buraco[np.random.choice(L * L, int(round(L * L * p)), replace=False)] = True
    n_aglomerado, borda = _aglomerado(buraco, L, LADO)
    alc, n_c, t = _dinamica(buraco, borda, L, b, LADO, t_max)
    return alc, round(n_c / n_aglomerado, 6), t


def _tarefa(a):
    p, s, teto = a
    return (p, s) + refaz(L_GRANDE, p, s, B, teto)


def ler_gravadas():
    """{(p, s): (desfecho, território, instante, teto)} das realizações de b = 1,07 e L = 3201 do Teste 5."""
    d = {}
    for linha in open(GRAVADAS, encoding='utf-8'):
        if linha.strip():
            r = json.loads(linha)
            if r['L'] == L_GRANDE and r['b'] == B:
                d[(r['p'], r['s'])] = (r['alc'], r['frac'], r['t'], r['teto'])
    return d


def ler_refeitas():
    d = {}
    if os.path.exists(REFEITAS):
        for linha in open(REFEITAS, encoding='utf-8'):
            try:
                r = json.loads(linha)
                d[(r['p'], r['s'])] = (r['alc'], r['frac'], r['t'])
            except (ValueError, KeyError):
                pass                              # linha cortada por uma interrupção: a realização é refeita
    return d


def linha_json(p, s, r):
    return json.dumps(dict(p=p, s=s, alc=r[0], frac=r[1], t=r[2])) + '\n'


def relatorio(antes, depois):
    """A tabela: por fração de buracos, os alcances dos dois programas e quantas realizações diferem em cada grandeza."""
    linhas = [f'b = 1,07, L = {L_GRANDE}: as realizações gravadas (teste5.py) e as refeitas (verif_limiar_3201.py)',
              '     p     realizações   alcançam: gravadas  refeitas   indecisas   diferenças: desfecho  território  instante']
    soma = np.zeros(6, int)
    for p in sorted({p for p, _ in depois}):
        c = [k for k in depois if k[0] == p]
        n = np.array([len(c), sum(antes[k][0] == 1 for k in c), sum(depois[k][0] == 1 for k in c),
                      sum(antes[k][0] != depois[k][0] for k in c), sum(antes[k][1] != depois[k][1] for k in c),
                      sum(antes[k][2] != depois[k][2] for k in c)])
        ind = sum(depois[k][0] == 2 for k in c)
        linhas.append(f'  {p:.4f}'.replace('.', ',') + f'{n[0]:14d}{n[1]:21d}{n[2]:10d}{ind:12d}{n[3]:23d}{n[4]:12d}{n[5]:10d}')
        soma += n
    linhas.append(f'   todos{soma[0]:14d}{soma[1]:21d}{soma[2]:10d}{sum(v[0] == 2 for v in depois.values()):12d}'
                  f'{soma[3]:23d}{soma[4]:12d}{soma[5]:10d}')
    iguais = sum(antes[k][:3] == depois[k] for k in depois)
    linhas.append(f'iguais nas três grandezas: {iguais} de {len(depois)}')
    for k in sorted(depois):
        if antes[k][:3] != depois[k]:
            linhas.append(f'  DIFERENTE: p = {k[0]}, s = {k[1]}: gravada {antes[k][:3]}, refeita {depois[k]}')
    return '\n'.join(linhas), iguais == len(depois)


def main():
    antes = ler_gravadas()
    rapido = '--conferir' in sys.argv
    n_proc = int(sys.argv[sys.argv.index('--processos') + 1]) if '--processos' in sys.argv else \
        max(1, (os.cpu_count() or 2) - 1)
    depois = {} if rapido else {k: v for k, v in ler_refeitas().items() if k in antes}
    faltam = [(p, s, antes[(p, s)][3]) for p, s in sorted(antes, key=lambda k: (k[1], k[0]))
              if (p, s) not in depois and (s < 3 or not rapido)]
    print(f'{len(antes)} realizações gravadas, {len(depois)} já refeitas, {len(faltam)} a refazer com {n_proc} processos',
          flush=True)
    refaz(51, 0.3, 0, B, 10)                      # compila uma vez, antes de abrir os processos
    ini = time.time()
    if faltam:
        with ProcessPoolExecutor(n_proc) as ex:
            feitas = [ex.submit(_tarefa, a) for a in faltam]
            f = None if rapido else open(REFEITAS, 'a', encoding='utf-8')
            for i, x in enumerate(as_completed(feitas), 1):
                p, s, *r = x.result()
                depois[(p, s)] = tuple(r)
                if f:
                    f.write(linha_json(p, s, r))
                    f.flush()
                if i % 100 == 0 or i == len(faltam):
                    print(f'  {i} de {len(faltam)} em {(time.time() - ini) / 60:.1f} min', flush=True)
            if f:
                f.close()
    texto, ok = relatorio(antes, depois)
    print(texto)
    if rapido:
        print('CONFERE (nada gravado)' if ok else 'HÁ DIFERENÇAS: mande esta saída')
        return
    if len(depois) == len(antes):
        with open(REFEITAS, 'w', encoding='utf-8', newline='\n') as f:      # em ordem, para o arquivo ser reprodutível
            f.writelines(linha_json(p, s, depois[(p, s)]) for p, s in sorted(depois))
        with open(TABELA, 'w', encoding='utf-8', newline='\n') as f:
            f.write(texto + '\n')
        print('  [gravado] resultados_verificacao/verif_limiar_3201.txt e .jsonl')
    print('AS REALIZAÇÕES CONFEREM' if ok else 'HÁ DIFERENÇAS: mande esta saída')


if __name__ == '__main__':
    main()
