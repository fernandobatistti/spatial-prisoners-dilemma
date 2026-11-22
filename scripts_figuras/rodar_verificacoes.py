"""
Roda, em sequência, todos os scripts de verificação de 16/10/2026 e empacota os resultados.

    python rodar_verificacoes.py            # tudo (cerca de 1 hora; o mais longo é o pareado)
    python rodar_verificacoes.py --teste    # versões curtas, para conferir que tudo roda (~5 min)

Coloque na pasta scripts_figuras (a mesma de engine_v2.py). Ao final, grava
resultados_verificacao.zip nesta pasta, com tudo o que os scripts escreveram em
resultados_verificacao/. É esse .zip que deve ser devolvido.

Ordem (do mais barato ao mais caro):
  1. tab_5_02_efeito_limiares.py    só lê dados                      segundos
  2. teste_sem_ajuste.py            só lê dados                      segundos
  3. verif_4_2_nucleos.py           simula 30 sementes por 6 passos  ~10 s
  4. verif_razao_critica.py         simula 30 trajetórias curtas     ~1 min
  4b. verif_5_4_mutacao.py         lê o Exp. B; o diagnóstico simula ~1 min
  5. periodos_atratores.py --rede61 simula 440 trajetórias            5 a 20 min
  6. mecanismo_pareado.py           simula 2400 pares (L = 101)      30 a 40 min, retomável
"""
import os
import shutil
import subprocess
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
TESTE = '--teste' in sys.argv
ROTEIRO = [
    ['tab_5_02_efeito_limiares.py'],
    ['teste_sem_ajuste.py'],
    ['verif_4_2_nucleos.py'],
    ['verif_razao_critica.py'],
    ['verif_5_4_mutacao.py', '--diagnostico'],
    ['periodos_atratores.py', '--rede61'] + (['--teste'] if TESTE else []),
    ['mecanismo_pareado.py'] + (['--teste'] if TESTE else []),
]

falhas = []
inicio = time.time()
for cmd in ROTEIRO:
    print(f"\n=== {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable] + cmd, cwd=AQUI)
    print(f'    ({time.time() - t0:.0f} s)', flush=True)
    if r.returncode != 0:
        falhas.append(cmd[0])

pasta = os.path.join(AQUI, 'resultados_verificacao')
if os.path.isdir(pasta):
    destino = shutil.make_archive(os.path.join(AQUI, 'resultados_verificacao' + ('_teste' if TESTE else '')),
                                  'zip', root_dir=AQUI, base_dir='resultados_verificacao')
    print(f'\n-> {destino}')
print(f'\ntempo total: {(time.time() - inicio) / 60:.1f} min')
print('tudo certo.' if not falhas else 'FALHARAM: ' + ', '.join(falhas))
