"""
previsao_parte_d.py — quanto falta da Parte D do Teste 5 (L = 3201), calculado só pelo tempo gasto.

    python previsao_parte_d.py                  # supõe 15 processos
    python previsao_parte_d.py --processos 10

Não lê nenhum desfecho: imprime só quantas sementes cada ponto já tem e quanto tempo as realizações
levaram, para que a decisão sobre a parada (200 ou 400 sementes, regra de interrupção do pré-registro)
seja tomada sem olhar resultados. Pode rodar com a Parte D em andamento; não grava nada.
"""
import collections
import json
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
ARQ = os.path.join(AQUI, 'teste5_moore1_eps1e-05_n09', 'resultados.jsonl')
ARQ_GRADE = os.path.join(AQUI, 'resultados_verificacao', 'grade_3201_teste5.json')


def main():
    nproc = int(sys.argv[sys.argv.index('--processos') + 1]) if '--processos' in sys.argv else 15
    if not os.path.exists(ARQ_GRADE) or not os.path.exists(ARQ):
        sys.exit('[ERRO] não achei a grade da Parte D ou o arquivo de resultados do Teste 5')
    grade = json.load(open(ARQ_GRADE, encoding='utf-8'))['grade']
    pontos = [(round(float(b), 4), round(float(p), 4)) for b, ps in grade.items() for p in ps]
    seg = collections.defaultdict(list)
    for linha in open(ARQ, encoding='utf-8'):
        if not linha.strip():
            continue
        try:
            r = json.loads(linha)
        except json.JSONDecodeError:
            continue                                   # a linha que está sendo gravada agora
        if r.get('parte') == 'D':
            seg[(round(r['b'], 4), round(r['p'], 4))].append(float(r['seg']))
    por_b = collections.defaultdict(list)
    for k in pontos:
        por_b[k[0]].append(k)
    print(f'Parte D: {len(pontos)} pontos, 400 sementes cada; projeção com {nproc} processos ocupados')
    print(f"  {'b':>6} | {'pontos':>6} | {'sementes por ponto':>18} | {'realizações':>11} | "
          f"{'min. por realização':>19} | {'horas de processo':>17}")
    feitas = tot_seg = 0
    media_b, n_b = {}, {}
    for b in sorted(por_b):
        ns = [len(seg.get(k, [])) for k in por_b[b]]
        s = sum(sum(seg.get(k, [])) for k in por_b[b])
        n = sum(ns)
        media_b[b], n_b[b] = (s / n if n else float('nan')), ns
        feitas += n
        tot_seg += s
        print(f'  {b:6.3f} | {len(por_b[b]):6d} | {min(ns):8d} a {max(ns):7d} | {n:11d} | '
              f'{media_b[b] / 60:19.1f} | {s / 3600:17.1f}')
    total = 400 * len(pontos)
    media = tot_seg / feitas if feitas else float('nan')
    print(f'  total: {feitas} de {total} realizações ({100 * feitas / total:.1f}%); {tot_seg / 3600:.1f} horas de '
          f'processo; média de {media / 60:.1f} minutos por realização')
    agora = time.time()
    for alvo in (200, 400):
        falta = sum(max(0, alvo - x) * (media_b[b] if media_b[b] == media_b[b] else media)
                    for b in por_b for x in n_b[b])
        horas = falta / nproc / 3600
        fim = time.strftime('%d/%m/%Y %H:%M', time.localtime(agora + horas * 3600))
        print(f'  até {alvo} sementes em todos os pontos: faltam cerca de {horas:.0f} horas ({horas / 24:.1f} dias); '
              f'término perto de {fim}')
    print('  (projeção pela média de cada b até agora; a ordem das rodadas é por semente, de modo que as já feitas'
          ' cobrem todos os pontos)')


if __name__ == '__main__':
    main()
