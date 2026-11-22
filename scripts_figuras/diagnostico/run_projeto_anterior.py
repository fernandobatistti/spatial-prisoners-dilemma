"""
Roda o motor da V4, versão anterior deste trabalho (diagnostico/engine.py, sem alterações) com a configuração
que o projeto usava e, em seguida, o plotter da época (diagnostico/plotter_fases_analise.py,
sem alterações), que refaz as figuras de análise da V4.

Configuração (a do topo de engine.py, repetida aqui para não depender de edições nele):
    L = 201, semente 44, b = 1,2, vizinhança de Moore, fração de buracos 0,407254,
    mutação mu_C = mu_D = 1e-4, epsilon = 0,01, colônia inicial 9 x 9 no centro,
    imitar o melhor (K_FERMI = 0), atualização síncrona, contorno periódico;
    STEPS = 20000, o valor do engine.py da época.

    python diagnostico/run_projeto_anterior.py        (alguns minutos)

Saídas, dentro de diagnostico/:
    b1.20_mutC0.0001_mutD0.0001_pbur0.407_pcoop0.000_vizmoore_upd1.00_prof1_toroide/
        data/L_201/log_semente_44.csv     a série gravada pelo motor antigo
        analise/                          as figuras do plotter antigo
Depois, fig_D_02_projeto_anterior.py faz a Figura D.2 a partir desse CSV.
"""
import os
import runpy
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
os.chdir(AQUI)

import engine as E                      # o motor da V4

E.STEPS = 20000
E.GERAR_FRAMES = False
E.CONTINUAR_SIMULACAO = False
E.CONFIG_SEMENTES = [44]
E.executar_simulacao()

# o plotter da época, sem alterações (lê a pasta do experimento acima)
runpy.run_path(os.path.join(AQUI, 'plotter_fases_analise.py'), run_name='__main__')
