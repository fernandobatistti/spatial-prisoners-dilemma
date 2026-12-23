"""
teste_sem_ajuste_3201.py — o teste sem ajuste do Apêndice A aplicado ao maior par de tamanhos, L = 1601 e 3201,
nos seis valores de b com sete tamanhos. Não simula nada; leva segundos.

    python teste_sem_ajuste_3201.py

Pré-registro: PREREGISTRO_saturacao_3201.md (22/12/2026, 22h39), escrito antes de olhar as contagens.
Usa os MESMOS critérios de teste_sem_ajuste.py (importados dele, sem alteração): razão >= 0,95; sobreposição
dos intervalos de Wilson (z = 1); queda menor que 2 ou 1 desvio-padrão, sigma^2 = P1(1-P1)/n1 + P2(1-P2)/n2;
P(1601) = 0 decai; e as duas convenções para os indecisos (não alcance, a da Tabela 5.1, ou alcance).
A lógica é a da função sem_ajuste de analise_testes_degraus.py (a mesma da Tabela A.10), com p escrito em
quatro casas, porque a grade de L = 3201 tem passos de 0,005 e 0,0025, e com os dois casos sem intervalo
ditos por extenso: o primeiro ponto da grade já decai, ou nenhum ponto decai.

Os dados são os da Tabela 5.1, montados por analise_teste5.carregar (com o Teste 5), nos tetos das estimativas:
12 000 passos em L = 1601 e 24 000 em 3201. A grade é a comum ao par (os p da grade de 3201 que também existem
em 1601), com as 400 realizações válidas nos dois tamanhos. Para comparar, a estimativa de ponto e o cruzamento
vêm de resultados_verificacao/tabelas_limiar.json (rode antes  python tabelas_limiar.py).

Grava resultados_verificacao/teste_sem_ajuste_3201.txt.
"""
import io
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import analise_teste5 as AT5        # noqa: E402  (só as funções; o main dele não roda)
import teste_sem_ajuste as TSA      # noqa: E402

ATD = AT5.ATD
VERIF = os.path.join(AQUI, 'resultados_verificacao')
SAIDA = os.path.join(VERIF, 'teste_sem_ajuste_3201.txt')
ARQ_JSON = os.path.join(VERIF, 'tabelas_limiar.json')
B_SEIS = [1.07, 1.29, 1.367, 1.45, 1.55, 1.633]
LA, LB = 1601, 3201
buf = io.StringIO()


def out(s=''):
    print(s, flush=True)
    buf.write(s + '\n')


def classificar(Db, ia):
    """A grade comum do par e, para cada p, P(LA), P(LB), queda/sigma e a marca de cada critério."""
    ps = [p for p in sorted(Db[LB]) if p in Db[LA]]
    ma, mb = ATD.TETO_L[LA], ATD.TETO_L[LB]
    if len(ATD.validas(Db[LA], ps, ma)) < ATD.N or len(ATD.validas(Db[LB], ps, mb)) < ATD.N:
        return None
    linhas, cl = [], {n: [] for n in TSA.CRITERIOS}
    for p in ps:
        a1 = ATD.alvo(ATD.estado(Db[LA][p], ma)[0], ia).astype(float)
        a2 = ATD.alvo(ATD.estado(Db[LB][p], mb)[0], ia).astype(float)
        sg = TSA._sigma(a1, a2)
        z = (a1.mean() - a2.mean()) / sg if sg > 0 else float('nan')
        marcas = []
        for n, crit in TSA.CRITERIOS.items():
            s = (a1.sum() > 0) and bool(crit(a1, a2))
            cl[n].append((p, 'S' if s else 'D'))
            marcas.append('satura' if s else 'decai')
        linhas.append((p, int(a1.sum()), int(a2.sum()), a1.mean(), a2.mean(), z, marcas))
    return ps, linhas, cl


def intervalo(cl):
    """O limiar entre o ponto anterior ao primeiro que decai e esse ponto, e se algum ponto satura depois dele
    (classificação não monotônica). Se o primeiro ponto da grade já decai, ou se nenhum decai, diz isso."""
    i_d = next((i for i, (p, c) in enumerate(cl) if c == 'D'), None)
    if i_d is None:
        return 'nenhum ponto decai na grade', False
    nao_mono = any(c == 'S' for p, c in cl[i_d + 1:])
    if i_d == 0:
        return 'decai já no primeiro ponto da grade', nao_mono
    return f'limiar entre {cl[i_d - 1][0]:.4f} e {cl[i_d][0]:.4f}', nao_mono


def main():
    ATD.TETO_L.setdefault(LB, AT5.TETOS[LB])
    D, _ = AT5.carregar(com_t5=True)
    J = json.load(open(ARQ_JSON, encoding='utf-8'))['b'] if os.path.exists(ARQ_JSON) else {}
    out(f'TESTE SEM AJUSTE COM L = {LA} E {LB} (critérios de teste_sem_ajuste.py; tetos '
        f'{ATD.TETO_L[LA]} e {ATD.TETO_L[LB]})')
    out('Pré-registro: PREREGISTRO_saturacao_3201.md (22/12/2026, 22h39).')
    out('Abaixo do limiar, P_alc também cai com L até se estabilizar: "satura" indica p abaixo do limiar;')
    out('"decai" pode ser p acima dele ou rede ainda pequena demais.')
    resumo = []
    for b in B_SEIS:
        Db = D[b]
        if LB not in Db or not Db[LB]:
            out(f'\nb = {b}: sem dados de L = {LB}')
            continue
        d = J.get(f'{b:g}', {})
        ponto, cruz = d.get('ponto'), d.get('cruzamento_final')
        out('\n' + '=' * 100)
        out(f'b = {b}  (estimativa de ponto {ponto:.4f}; cruzamento ({LA}, {LB}) {cruz:.4f})' if ponto else f'b = {b}')
        for ia in (False, True):
            conv = 'indecisos como alcance' if ia else 'indecisos como não alcance (convenção da Tabela 5.1)'
            r = classificar(Db, ia)
            if r is None:
                out(f'   {conv}: dados incompletos; nada a fazer')
                continue
            ps, linhas, cl = r
            out(f'\n   {conv}')
            out(f"   {'p':>7} | {'alc ' + str(LA):>9} {'alc ' + str(LB):>9} | {'P(' + str(LA) + ')':>8} "
                f"{'P(' + str(LB) + ')':>8} | {'queda/σ':>7} | " + ' '.join(f'{n:>10}' for n in TSA.CRITERIOS))
            for p, n1, n2, P1, P2, z, marcas in linhas:
                zs = '    n/d' if not np.isfinite(z) else f'{z:+7.2f}'
                out(f'   {p:7.4f} | {n1:9d} {n2:9d} | {P1:8.4f} {P2:8.4f} | {zs} | '
                    + ' '.join(f'{m:>10}' for m in marcas))
            for n in TSA.CRITERIOS:
                iv, nm = intervalo(cl[n])
                out(f'   {n:>12}: {iv}' + ('   [não monotônico]' if nm else ''))
                if not ia:
                    resumo.append((b, n, iv, nm))
    out('\n' + '=' * 100)
    out('RESUMO (convenção da Tabela 5.1)')
    for b, n, iv, nm in resumo:
        out(f'   b = {b:<6} {n:>12}: {iv}' + ('   [não monotônico]' if nm else ''))
    os.makedirs(VERIF, exist_ok=True)
    with open(SAIDA, 'w', encoding='utf-8') as f:
        f.write(buf.getvalue())
    print(f'\n(gravado em {os.path.relpath(SAIDA, AQUI)})')


if __name__ == '__main__':
    main()
