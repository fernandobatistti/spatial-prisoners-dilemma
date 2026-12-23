"""
Parte D do Teste 5 numa segunda máquina, sem mexer em teste5.py.

As realizações são as mesmas de teste5.py --partes D (mesma grade, mesmas sementes 2000 + s, mesmo teto),
calculadas pelas mesmas funções. Só mudam duas coisas:
  - a ordem: as sementes vão de 399 para baixo, enquanto a máquina principal sobe a partir de 0;
  - a pasta: grava em teste5_maquina2_moore1_eps1e-05_n09/resultados.jsonl, nunca no arquivo da principal.
Quando as duas se encontrarem (veja juntar_teste5.py --estado), pare as duas com Ctrl+C e junte com
juntar_teste5.py --juntar.

    python teste5.py --teste                            # antes: confere esta máquina contra o Teste 4 (~5 min)
    python teste5_maquina2.py --processos 16
    python teste5_maquina2.py --processos 16 --pular C:\\caminho\\resultados.jsonl
          # opcional: não refaz as realizações já gravadas nesse arquivo (uma cópia do da principal)

Pode ser interrompido e retomado com o mesmo comando. Não imprime nenhum desfecho: a regra do
pré-registro (nada de resultados de D antes do fim) continua valendo.
"""
import json
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import teste5 as T5  # noqa: E402

PASTA2 = os.path.join(AQUI, 'teste5_maquina2_moore1_eps1e-05_n09')


def main():
    args = sys.argv[1:]
    nproc = max(1, min(16, (os.cpu_count() or 2) - 1))
    if '--processos' in args:
        nproc = int(args[args.index('--processos') + 1])
    lista = T5.tarefas(['D'], T5.N_SEMENTES)
    lista.sort(key=lambda a: -a[4])            # sementes de 399 para baixo; dentro de uma semente, a ordem de teste5
    if '--pular' in args:
        arq = args[args.index('--pular') + 1]
        feitas = set(T5.ler(arq))
        antes = len(lista)
        lista = [a for a in lista if a not in feitas]
        print(f'[maquina2] {antes - len(lista)} realizações já gravadas em {arq} ficam de fora', flush=True)
    T5.rodar(lista, PASTA2, nproc)
    print('\npronto nesta máquina. Próximo passo: python juntar_teste5.py --estado <arquivo desta máquina>')


if __name__ == '__main__':
    main()
