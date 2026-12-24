# Guia de reprodução

Esta pasta tem o motor (`engine_v2.py`), os programas dos experimentos, os programas de análise, os scripts das figuras e
tabelas e, em subpastas, os dados gravados. Os números de figuras, tabelas e seções abaixo são os da dissertação
(`../Dissertacao.pdf`). Dentro dos programas e dos pré-registros, eles são os da versão do texto em que cada um foi escrito. O
Apêndice E descreve cada programa, e o Apêndice F, os testes com regras fixadas antes.

    pip install -r ../requirements.txt
    python gerar_figuras.py            # refaz todas as figuras a partir dos dados gravados
    python gerar_figuras.py 2_1 5_0    # só as que casam com os trechos dados

As figuras precisam de uma instalação de LaTeX (`usetex`) e vão para `../figuras/`, a pasta lida pelo texto. O nome do
script vem de uma numeração antiga das figuras e pode não coincidir com o número atual; a tabela abaixo dá a
correspondência. O nome do arquivo PDF é o que o LaTeX usa.

Quase todos os scripts de figura dispensam o Numba: usam `nucleo_numpy.py`, equivalente passo a passo ao motor com a regra de
imitar o melhor (`K_FERMI = 0`). Quatro chamam o próprio motor: `fig_4_03_06_nowak_livro.py`, `fig_5_04b_decisao_local.py`,
`fig_5_06b_nucleo.py` e `fig_5_07b_mutacao_encolhe.py`. `sympy` só é usado em `verificacoes_apendices.py`, e `powerlaw`, em
`fig_D_02_projeto_anterior.py`.

## Figuras

| figura | assunto | script | arquivo | dados gravados por | tempo |
|---|---|---|---|---|---|
| 2.1 | Aproximação de campo médio | `fig_2_01_campo_medio.py` | `campo_medio.pdf` | — | s |
| 2.2 | O simplex de três estratégias | `fig_2_02_simplex.py` | `figura_simplex.pdf` | — | s |
| 2.3 | O Dilema do Prisioneiro no campo médio | `fig_2_03_replicador.py` | `replicador_dp.pdf` | — | s |
| 2.4 | Vizinhanças de um sítio na rede quadrada | `fig_2_04_vizinhancas.py` | `vizinhancas.pdf` | — | s |
| 2.5 | Condições de contorno periódicas | `fig_2_05_06_contornos.py` | `Figura_Toroide.pdf` | — | s |
| 2.6 | Condições de contorno de parede | `fig_2_05_06_contornos.py` | `Figura_Parede.pdf` | — | s |
| 2.7 | A regra de imitar o melhor | `fig_2_07_08_regras_imitacao.py` | `Figura_Imitate_Best.pdf` | — | s |
| 2.8 | A probabilidade de imitação da regra de Fermi | `fig_2_07_08_regras_imitacao.py` | `Figura_Regra_Fermi.pdf` | — | s |
| 2.9 | Esquemas de atualização | `fig_2_09_atualizacao.py` | `sincrono_assincrono_real.pdf` | — | s |
| 2.10 | Os três tipos de comparação de ganhos | `fig_2_10_comparacoes.py` | `comparacoes_ganhos.pdf` | — | s |
| 2.11 | Os limiares k/m e o destino de um desertor único | `fig_2_11_limiares_km.py` | `limiares_km.pdf` | — | s |
| 2.12 | Desertor único nos três primeiros intervalos de b | `fig_2_12_16_estruturas.py` | `estrutura_desertor_unico.pdf` | — | ~30 s |
| 2.13 | O fractal dinâmico de um desertor único | `fig_2_12_16_estruturas.py` | `estrutura_caleidoscopio.pdf` | — | ~30 s |
| 2.14 | Desertor único acima de 5/3 | `fig_2_12_16_estruturas.py` | `estrutura_invasao_cruz.pdf` | — | ~30 s |
| 2.15 | Um caminhante de dez cooperadores | `fig_2_12_16_estruturas.py` | `estrutura_caminhante.pdf` | — | ~30 s |
| 2.16 | O big bang de cooperação | `fig_2_12_16_estruturas.py` | `estrutura_big_bang.pdf` | — | ~30 s |
| 2.17 | As duas conectividades numa mesma configuração | `fig_2_17_21_percolacao.py` | `conectividade.pdf` | — | ~5 min* |
| 2.18 | Percolação de sítios com conectividade de Moore | `fig_2_17_21_percolacao.py` | `aglomerados_moore.pdf` | — | ~5 min* |
| 2.19 | Parâmetro de ordem, massa média e comprimento de correlação | `fig_2_17_21_percolacao.py` | `parametro_ordem.pdf` | — | ~5 min* |
| 2.20 | O comprimento de correlação | `fig_2_17_21_percolacao.py` | `comprimento_correlacao.pdf` | — | ~5 min* |
| 2.21 | A probabilidade de cruzamento | `fig_2_17_21_percolacao.py` | `cruzamento_percolacao.pdf` | — | ~5 min* |
| 2.22 | Distância química em redes diluídas | `fig_2_22_distancia_quimica.py` | `distancia_quimica.pdf` | — | ~2 min* |
| 2.23 | O algoritmo de queima | `fig_2_23_queima.py` | `queima_passos.pdf` | — | s |
| 2.24 | Ganhos na fronteira entre cooperadores e desertores | `fig_2_24_ganhos_frente.py` | `ganhos_frente.pdf` | — | s |
| 2.25 | A resposta de uma frente reta em um passo | `fig_2_25_forca_frente.py` | `forca_local_frente.pdf` | — | ~2 min* |
| 2.26 | Os dois limiares e os três regimes | `fig_2_27_28_limiares.py` | `limiares_eixo.pdf` | — | s |
| 2.27 | Um estado final em cada regime | `fig_2_27_28_limiares.py` | `limiares_exemplos.pdf` | — | s |
| 2.28 | Percolação direcionada por ligações | `fig_2_29_percolacao_direcionada.py` | `percolacao_direcionada.pdf` | — | s |
| 2.29 | O protocolo de espalhamento aplicado à queima | `fig_2_30_espalhamento_queima.py` | `espalhamento_queima.pdf` | — | ~6 min* |
| 3.1 | Substratos aninhados | `fig_3_aninhamento.py` | `substrato_aninhado.pdf` | — | s |
| 3.2 | Observáveis num substrato diluído | `fig_3_01_observaveis.py` | `observaveis_colonia.pdf` | — | ~1 min* |
| 3.3 | Os pontos simulados do limiar dinâmico | `fig_3_grades_limiar.py` | `limiar_grades.pdf` | — | s |
| 3.4 | Os três estimadores do limiar dinâmico | `fig_3_estimadores.py` | `estimadores_limiar.pdf` | `varredura_limiar_dinamico.py` | s |
| 4.1 | Validação com condição inicial aleatória | `fig_4_01_validacao_nowak.py` | `validacao_rho_b.pdf` | `validacao_ampliada.py` | s |
| 4.2 | Três realizações com condição inicial aleatória | `fig_4_02_aleatoria.py` | `validacao_aleatoria.pdf` | — | ~10 s |
| 4.3 | Reprodução da Figura 9.2 de Nowak (2006) | `fig_4_03_06_nowak_livro.py` | `nowak_fig9_2.pdf` | — | ~1 min |
| 4.4 | Reprodução da Figura 9.7 de Nowak (2006) | `fig_4_03_06_nowak_livro.py` | `nowak_fig9_7.pdf` | — | ~1 min |
| 4.5 | Reprodução das Figuras 9.10 e 9.11 de Nowak (2006) | `fig_4_03_06_nowak_livro.py` | `nowak_fig9_10_11.pdf` | — | ~1 min |
| 4.6 | Reprodução da Figura 9.12 de Nowak (2006) | `fig_4_03_06_nowak_livro.py` | `nowak_fig9_12.pdf` | — | ~1 min |
| 4.7 | O controle balístico | `fig_4_07_controle_balistico.py` | `controle_balistico.pdf` | `validacao_ampliada.py` | s |
| 5.1 | A probabilidade de alcance | `fig_5_01_03_limiar_dinamico.py` | `analise_3_alcance.pdf` | `varredura_grosseira.py` e `varredura_limiar_dinamico.py` | ~2 min |
| 5.2 | O diagrama do limiar dinâmico | `fig_5_02_diagrama_limiar.py` | `limiar_diagrama.pdf` | `tabelas_limiar.py` | s |
| 5.3 | Os estimadores do limiar contra o tamanho da rede | `fig_5_03_estimadores_L.py` | `limiar_tamanho_finito.pdf` | `tabelas_limiar.py` | s |
| 5.4 | As razões críticas que decidem as mudanças de estratégia | `fig_5_04_razoes_criticas.py` | `mecanismo_1_razoes.pdf` | `mecanismo_fronteira.py` | s |
| 5.5 | Um avanço real | `fig_5_04b_decisao_local.py` | `decisao_avanco.pdf` | `mecanismo_fronteira.py` | s |
| 5.6 | O mesmo substrato dos dois lados de 8/5 | `fig_5_04b_decisao_local.py` | `par_8_5.pdf` | `mecanismo_fronteira.py` | s |
| 5.7 | A frente comparada à queima | `fig_5_05_frente_queima.py` | `espalhamento_1_series.pdf` | `espalhamento_frente.py` | s |
| 5.8 | O espalhamento da colônia nos três degraus | `fig_5_05b_expoente_espalhamento.py` | `espalhamento_3_expoente.pdf` | `espalhamento_rmedio.py` | s |
| 5.9 | O expoente efetivo perto do limiar | `fig_5_05b_expoente_espalhamento.py --critico-dissertacao` | `espalhamento_4_critico.pdf` | `espalhamento_rmedio.py` | s |
| 5.10 | A probabilidade de alcance com mutação | `fig_5_06_mutacao_v2.py` | `mutacao_v2_alcance.pdf` | `mutacao_v2.py` | s |
| 5.11 | Os alcances antes de qualquer nucleação | `fig_5_06_mutacao_v2.py` | `mutacao_v2_diagrama.pdf` | `mutacao_v2.py` | s |
| 5.12 | O nascimento de um núcleo | `fig_5_06b_nucleo.py` | `mutacao_v2_nucleo.pdf` | `mutacao_v2.py` | ~1 min |
| 5.13 | O raio da colônia contra t e contra μ t | `fig_5_06_mutacao_v2.py` | `mutacao_v2_colapso.pdf` | `mutacao_v2.py` | s |
| 5.14 | φ e τ_a contra a fração de buracos | `fig_5_07_evento_raro_v2.py` | `raro_v2_locais.pdf` | `final_55.py` | ~1 min |
| 5.15 | As avalanches em L=101 | `fig_5_07_evento_raro_v2.py` | `raro_v2_avalanches.pdf` | `final_55.py` | ~1 min |
| 5.16 | Uma mutação que deixa a colônia menor | `fig_5_07b_mutacao_encolhe.py` | `raro_v2_encolhe.pdf` | `final_55.py` | ~1 min |
| 5.17 | O teste decisivo contra a taxa de mutação | `fig_5_07_evento_raro_v2.py` | `raro_v2_decisivo.pdf` | `final_55.py` e `mutacao_v2.py` | ~1 min |
| A.1 | Redes complementares | `fig_A_01_05_percolacao.py` | `redes_complementares.pdf` | — | ~15 s* |
| A.2 | Dimensão por escala | `fig_A_01_05_percolacao.py` | `dimensao_escala.pdf` | — | ~15 s* |
| A.3 | Fractais determinísticos | `fig_A_01_05_percolacao.py` | `fractais_deterministicos.pdf` | — | ~15 s* |
| A.4 | A dimensão de massa do aglomerado de percolação | `fig_A_01_05_percolacao.py` | `massa_raio.pdf` | `fig_2_17_21_percolacao.py` | ~15 s* |
| A.5 | A massa do maior aglomerado contra L | `fig_A_01_05_percolacao.py` | `massa_tamanho.pdf` | — | ~15 s* |
| A.6 | O cone de luz da invasão por imitação | `fig_A_06_cone_luz.py` | `cone_luz.pdf` | — | s |
| A.7 | Uma frente reta de cooperadores contra desertores | `fig_A_07_regimes_frente.py` | `regimes_frente.pdf` | — | s |
| A.8 | O valor-p do teste de McNemar | `fig_A_mcnemar.py` | `mcnemar_binomial.pdf` | — | s |
| B.1 | Os ganhos na evolução de um desertor único | `fig_B_01_02_ganhos.py` | `ganhos_desertor_unico.pdf` | — | s |
| B.2 | Ganhos em volta de um aglomerado 3x3 de cooperadores | `fig_B_01_02_ganhos.py` | `ganhos_aglomerado_3x3.pdf` | — | s |
| D.1 | O diagrama de fases da V3 | `fig_D_01_diagrama_v3.py` | `diagrama_v3.pdf` | a V3 (`diagnostico/v3/`) e `tabelas_limiar.py` | s |
| D.2 | As três análises da V4 | `fig_D_02_projeto_anterior.py` | `projeto_anterior.pdf` | — | s |
| D.3 | O diagnóstico da medida anterior | `fig_D_03_diagnostico.py` | `diagnostico_semente44_L201.pdf` | — | s |

\* só na primeira vez: esses scripts simulam e guardam o resultado em `dados_*.json`, `percolacao_*.json` ou `.npz`, com os
parâmetros usados, e só recalculam se algum parâmetro mudar.

## Tabelas

As tabelas sem programa são de definições, de contas à mão ou resumos de outras.

| tabela | assunto | programa | dados gravados por |
|---|---|---|---|
| 2.1 | Limiares de percolação de sítios na rede quadrada | — | — |
| 2.2 | Expoentes críticos da percolação | — | — |
| 3.1 | Parâmetros do modelo | — | — |
| 3.2 | Conferências do código | os programas citados em cada linha | — |
| 3.3 | Os outros experimentos sem mutação | — | — |
| 3.4 | Os experimentos com mutação | — | — |
| 4.1 | O destino de um desertor único | `verificacoes_apendices.py` | — |
| 4.2 | Os estados finais com condição inicial aleatória | `tab_4_tabelas.py` | `validacao_ampliada.py` |
| 4.3 | O tamanho finito com condição inicial aleatória | `tab_4_tabelas.py` | `validacao_ampliada.py` |
| 4.4 | As três leituras da condição inicial da Figura 9.2 de Nowak (2006) | `tab_4_tabelas.py` | `validacao_ampliada.py` |
| 4.5 | O painel de b=1,70 da Figura 9.2 de Nowak (2006) | `tab_4_tabelas.py` | `validacao_ampliada.py` |
| 4.6 | Os períodos dos atratores | `tab_4_tabelas.py` | `periodos_atratores.py` |
| 4.7 | O custo por passo do motor | `tab_4_tabelas.py` | `benchmark_engine.py` |
| 5.1 | O limiar dinâmico de invasão | `tabelas_limiar.py` | `varredura_limiar_dinamico.py`, `varredura_L801.py`, `testes_estresse.py`, `testes_degraus.py`, `teste5.py` e `teste6.py` |
| 5.2 | O efeito de cada limiar k/m sobre a invasão | `tab_5_02_efeito_limiares.py` | `varredura_limiar_dinamico.py` |
| 5.3 | O confronto pareado nos quatro tamanhos | `tab_5_03_pareado_limiares.py` | `varredura_limiar_dinamico.py`; o bloco final da saída, também `teste6.py` |
| 5.4 | Os degraus do limiar | `tabelas_limiar.py` | `varredura_limiar_dinamico.py`, `varredura_L801.py`, `testes_estresse.py`, `testes_degraus.py`, `teste5.py` e `teste6.py` |
| 5.5 | A extrapolação com outras escolhas | `tabelas_limiar.py` | `varredura_limiar_dinamico.py`, `varredura_L801.py`, `testes_estresse.py`, `testes_degraus.py` e `teste5.py` |
| 5.6 | A meia altura e o cruzamento por tamanho | `tabelas_limiar.py` | `varredura_limiar_dinamico.py`, `varredura_L801.py`, `testes_estresse.py`, `testes_degraus.py` e `teste5.py` |
| 5.7 | Os testes fora da amostra | `analise_L801.py`, `analise_testes_estresse.py`, `analise_testes_degraus.py` e `analise_teste5.py` | `varredura_L801.py`, `testes_estresse.py`, `testes_degraus.py` e `teste5.py` |
| 5.8 | O destino das realizações indecisas | `analise_teste6.py` | `teste6.py` |
| 5.9 | O teste sem ajuste dentro de uma só amostra | `analise_teste7.py` | `teste7.py` e `teste6.py` |
| 5.10 | As verificações da estimativa com quatro tamanhos | `fig_5_01_robustez.py` | `testes_banca.py` |
| 5.11 | As razões decisivas | `fig_5_04_razoes_criticas.py` | `mecanismo_fronteira.py` |
| 5.12 | De que lado da fronteira caem os buracos | `buracos_fronteira.py` | `mecanismo_fronteira.py` |
| 5.13 | A primeira divergência entre as trajetórias | `mecanismo_pareado.py` | — |
| 5.14 | A frente no estado ancorado | `mecanismo_pareado.py` | — |
| 5.15 | O mecanismo local da retirada em 8/5 | `busca_canal_retirada.py` | `mecanismo_fronteira.py` |
| 5.16 | O confronto pareado em L=101 | `mecanismo_pareado.py` | — |
| 5.17 | A dinâmica da frente | `fig_5_05_frente_queima.py` | `espalhamento_frente.py` |
| 5.18 | Os expoentes efetivos em t ≈ 100 | `fig_5_05b_expoente_espalhamento.py` | `espalhamento_rmedio.py` |
| 5.19 | O expoente efetivo perto do limiar, por instante | `fig_5_05b_expoente_espalhamento.py` | `espalhamento_rmedio.py` |
| 5.20 | A fronteira com mutação | `fig_5_06_mutacao_v2.py` | `mutacao_v2.py` |
| 5.21 | A fronteira com mutação e o horizonte de cada realização | `fig_5_01_robustez.py` | `testes_banca.py` e `mutacao_v2.py` |
| 5.22 | A altura dos degraus com e sem mutação | `fig_5_06_mutacao_v2.py` | `mutacao_v2.py` |
| 5.23 | A fronteira só com a mutação dos desertores | `fig_5_06_mutacao_v2.py` | `mutacao_v2.py` |
| 5.24 | O tamanho dos núcleos ao nascer | `fig_5_06_mutacao_v2.py` | `mutacao_v2.py` |
| 5.25 | O evento raro por célula | `fig_5_07_evento_raro_v2.py` | `final_55.py` |
| 5.26 | φ e τ_a com a frente no mesmo estágio | `fig_5_07_evento_raro_v2.py` | `final_55.py` |
| 5.27 | A massa ganha nas avalanches | `fig_5_07_evento_raro_v2.py` | `final_55.py` |
| 5.28 | O número de mutações até o alcance | `fig_5_07_evento_raro_v2.py` | `final_55.py` |
| 5.29 | O teste decisivo | `analise_h3_estimador.py` | `final_55.py` e `mutacao_v2.py` |
| 5.30 | O tempo de alcance previsto contra o medido | `fig_5_07_evento_raro_v2.py` | `final_55.py` e `mutacao_v2.py` |
| 6.1 | As hipóteses e o que a dissertação mediu | — | — |
| A.1 | O maior valor admissível de ε | `verificacoes_apendices.py` | — |
| A.2 | A dimensão por escala de objetos comuns e de fractais | — | — |
| A.3 | A massa do maior aglomerado dentro de um disco | `fig_A_01_05_percolacao.py` | `fig_2_17_21_percolacao.py` |
| A.4 | A massa do maior aglomerado contra o lado da rede | `fig_A_01_05_percolacao.py` | — |
| A.5 | Expoentes e valores no limiar das grandezas de percolação | — | — |
| A.6 | A maior diferença entre as curvas de R_L | `fig_2_17_21_percolacao.py` | — |
| A.7 | Ganhos numa frente reta | — | — |
| A.8 | O teste sem ajuste | `teste_sem_ajuste.py` | `varredura_limiar_dinamico.py` |
| A.9 | O teste sem ajuste com L=801 e 1601 | `teste_sem_ajuste_1601.py` | `varredura_L801.py` e `testes_estresse.py` |
| A.10 | O teste sem ajuste entre 4/3 e 5/3 | `analise_testes_degraus.py` | `testes_degraus.py` |
| A.11 | O teste sem ajuste com L=1601 e 3201 | `teste_sem_ajuste_3201.py` | `varredura_L801.py`, `testes_estresse.py`, `testes_degraus.py` e `teste5.py` |
| A.12 | As quatro casas do confronto pareado | — | — |
| B.1 | Ganhos em t=1 com o quadrado de desertores | — | — |
| B.2 | Ganhos em t=2 com a cruz de desertores | — | — |
| D.1 | A fronteira da invasão no diagrama da V3 | `fig_D_01_diagrama_v3.py` | a V3 (`diagnostico/v3/`) e `tabelas_limiar.py` |
| E.1 | Colunas do arquivo de dados | — | — |
| F.1 | Os testes com regras fixadas antes | — | — |

As tabelas do limiar saem todas de `tabelas_limiar.py`, que calcula cada estimativa uma única vez, grava os números em
`resultados_verificacao/tabelas_limiar.json` (lido pelas Figuras 5.2, 5.3 e D.1 e pela Seção 5.4) e, com `--conferir`, compara as
tabelas do texto com as que acabou de gerar.

## Experimentos e dados

Os arquivos guardam o resultado de cada realização, e não médias. A semente da realização s é 2000 + s em todos os experimentos
do Capítulo 5: com o mesmo L e a mesma fração de buracos p, é o mesmo substrato. Quase todos os executores são paralelos e
retomáveis e têm a opção `--conferir` (em `teste5.py`, `teste6.py` e `teste7.py`, `--teste`), que refaz realizações gravadas e compara, semente a semente.

| experimento | programa | pasta | realizações | tamanho |
|---|---|---|---|---|
| limiar, L = 51 a 401, onze valores de b (Seção 5.1) | `varredura_limiar_dinamico.py`, completado por `limiar_400_paralelo.py` | `limiar_dinamico_v3_moore1_eps1e-05_n09/` | 156 800 | 6 MB |
| varredura grosseira (Seção 5.1) | `varredura_grosseira.py` | `varredura_grosseira/` | 34 100 | 1 MB |
| limiar, L = 801, b = 1,07 e 1,29 | `varredura_L801.py` | `limiar_dinamico_L801_moore1_eps1e-05_n09/` | 4800 | 0,5 MB |
| limiar, L = 1601, b = 1,07 e 1,29; confronto em 7/5 em L = 801 | `testes_estresse.py` | `testes_estresse_moore1_eps1e-05_n09/` | 8000 | 0,9 MB |
| os degraus com L = 801 e 1601; controle em b = 1,70 | `testes_degraus.py` | `testes_degraus_moore1_eps1e-05_n09/` | 33 600 | 7 MB |
| cauda e grade fina em L = 1601, teto de 48 000 passos e L = 3201 | `teste5.py` (com `teste5_maquina2.py` e `juntar_teste5.py`) | `teste5_moore1_eps1e-05_n09/` | 28 078 | 6 MB |
| as realizações indecisas com teto de 20 000 passos | `diagnostico_indecisos.py` | `diagnostico_indecisos_moore1_eps1e-05_n09/` | 282 | 0,1 MB |
| as indecisas dos seis b com sete tamanhos e as outras de L = 3201, refeitas por ciclos locais (Teste 6) | `teste6.py` (com `dinamica_local.py`) | `teste6_moore1_eps1e-05_n09/` | 18 176 | 4 MB |
| L = 3201 com as sementes 2400 a 2799, três p em cada um dos seis b (Teste 7) | `teste7.py` (com `dinamica_local.py`) | `teste7_moore1_eps1e-05_n09/` | 7200 | 1,5 MB |
| grade fina, colônia inicial e horizonte da mutação | `testes_banca.py` | `testes_banca_moore1_eps1e-05/` | 30 150 | 3 MB |
| catálogo das razões críticas (Seção 5.2) | `mecanismo_fronteira.py`, completado por `mecanismo_1000_paralelo.py` | `mecanismo_v1_moore1_eps1e-05_n09/` | 1000 por ponto | 109 MB |
| frente e queima (Seção 5.3) | `espalhamento_frente.py` | `espalhamento_v1_b1.0700_moore1_n09/` | | 6 MB |
| expoente de espalhamento nos três degraus | `espalhamento_rmedio.py --b ...` | `espalhamento_rmedio_b*_moore1_n09/` | 1080 por b | 16 MB |
| espalhamento perto do limiar, L = 1001 e 2001 | `espalhamento_rmedio.py --critico --L ...` | `espalhamento_rmedio_critico_b1.0700_L*_moore1_n09/` | 420 e 240 | 3 MB |
| mutação como ruído (Seção 5.4) | `mutacao_v2.py` | `mutacao_v2_moore1_eps1e-05_n09/` | 59 280 | 59 MB |
| critério de nucleação | `teste_nucleacao.py` | `teste_nucleacao_moore1_eps1e-05_n09/` | 10 000 | 3 MB |
| evento raro, teste decisivo de H3 e tamanho (Seção 5.5) | `final_55.py` | `final_55_moore1_eps1e-05_n09/` | 5500, 3200 e 60 | 89 MB |
| validação (Capítulo 4) | `validacao_ampliada.py` | `validacao_ampliada/` | | 1 MB |
| figuras do livro de Nowak (Seção 4.3) | `fig_4_03_06_nowak_livro.py` | `nowak_livro/` | | 4 MB |
| versões anteriores do trabalho (Apêndice D) | programas em `diagnostico/` | `diagnostico/`, `v2_b1.2000_*/` | | 23 MB |

`mutacao_v1_moore1_eps1e-05_n09/` e `evento_raro_v1_moore1_eps1e-05_n09/` são versões anteriores dos dois experimentos com
mutação; usam-nas as opções `--conferir` de `mutacao_v2.py` e de `final_55.py` e a conferência `verif_5_4_mutacao.py`.
`rodada_janela.py` é o cálculo restrito à colônia, usado por `testes_estresse.py`, `testes_degraus.py` e `teste5.py`;
`python rodada_janela.py --conferir` o compara com o motor. `verif_limiar_3201.py` refaz por outro algoritmo, sem o motor nem a
janela, as 2400 realizações de b = 1,07 em L = 3201 e as compara com as gravadas. `dinamica_local.py` atualiza só a vizinhança dos
sítios que mudaram e decide as colônias por ciclos locais, sem teto de passos (Apêndice C); `teste6.py` o usa para decidir as
realizações que o motor deixou indecisas, e `teste7.py`, para as realizações com sementes novas. `verif_alcance_3201.py` refaz por força
bruta, sem usar `dinamica_local.py`, 720 das realizações do Teste 7 e compara o alcance máximo de cada uma.

Os tamanhos maiores custam caro: os degraus levaram 246 h de processador, e L = 3201, cerca de 1640 h na janela, com até 3,9 h por
realização. As mesmas realizações de L = 3201, refeitas por ciclos locais, levaram 85 h, e as 7200 do Teste 7, 47 h
(`custo_realizacoes.py`). O cabeçalho de cada programa dá a sua estimativa de tempo com 15 processos.

## Testes com regras fixadas antes

Os arquivos `PREREGISTRO_*.md` têm as previsões, as regras de decisão e as expectativas, escritas antes de cada rodada ou, quando
os dados já existiam, antes da análise. Os vereditos estão no Apêndice F.

| arquivo | data | análise |
|---|---|---|
| `PREREGISTRO_testes.md` (Testes 1 a 3) | 08/12/2026 | `analise_testes_estresse.py`, `queima_incerteza.py` |
| `PREREGISTRO_teste4.md` | 08/12/2026 | `analise_testes_degraus.py` |
| `PREREGISTRO_teste5.md` | 10/12/2026 | `analise_teste5.py` |
| `PREREGISTRO_teste_nucleacao.md` | 14/12/2026 | `teste_nucleacao.py` |
| `PREREGISTRO_independencia_tamanhos.md` | 16/12/2026 | `verif_independencia_tamanhos.py` |
| `PREREGISTRO_saturacao_3201.md` | 22/12/2026 | `teste_sem_ajuste_3201.py` |
| `PREREGISTRO_teste6.md` | 23/12/2026, com adendo de 24/12 | `analise_teste6.py` |
| `PREREGISTRO_teste7.md` | 24/12/2026, publicado na versão 1.4, antes da rodada | `analise_teste7.py` |

As previsões e as grades fixadas antes estão em `resultados_verificacao/` (`previsoes_teste4.json`, `previsoes_teste5.json`,
`grade_1601_teste4.json` e `grade_3201_teste5.json`), com a data e a hora em que foram gravadas. Duas ressalvas:

- Em `previsoes_teste4.json`, o campo `havia_dados_do_tamanho_previsto` diz `false` nos quatro valores de b, porque o programa só
  olhou os arquivos do próprio Teste 4. Em b = 1,367 e 1,45, parte das realizações de L = 801 já era conhecida, do Teste 2: essas
  duas previsões não eram cegas.
- A previsão de L = 801 em b = 1,07 e 1,29 não tem arquivo de regras. O programa que a calcula, `analise_L801.py`, foi escrito
  antes da simulação; a regra de decisão foi escrita depois.

## Outros números do texto

Estes programas dão os números do texto que não acompanham uma figura. Quase todos gravam o que imprimem em
`resultados_verificacao/`.

| programa | o que dá | simula? | tempo |
|---|---|---|---|
| `verificacoes_apendices.py` | as contas dos Apêndices A e B; `python verificacoes_apendices.py A5` roda uma seção | não | ~2 min |
| `analise_h3_estimador.py` | a Tabela 5.29 e os números da Seção 5.5.6 | não | ~10 s |
| `teste_sem_ajuste.py`, `teste_sem_ajuste_1601.py`, `teste_sem_ajuste_3201.py` | o teste sem ajuste do Apêndice A | não | s |
| `cota_suporte.py` | a distância entre a cota e o limiar | não | s |
| `custo_realizacoes.py` | em quantos passos as realizações se decidem, as horas de L = 3201 e o ganho da atualização local (Seção 3.2) | não | s |
| `verif_ajuste_nao_linear.py` | o exemplo do ajuste não linear do Apêndice A | não | s |
| `diagnostico_critico.py` | o erro das curvas perto do limiar e a dimensão de massa | não | |
| `indecisos_degraus.py` | o estado das realizações indecisas dos degraus | não | s |
| `verif_5_4_mutacao.py` | os horizontes e a estacionariedade da Seção 5.4; a nucleação do Apêndice B | não; `--diagnostico` refaz um evento | s |
| `verif_4_2_nucleos.py` | os primeiros passos da validação (Seção 4.2) | sim | ~10 s |
| `verif_razao_critica.py` | o critério da razão crítica contra o motor (Seção 5.2.1) | sim | ~1 min |
| `verif_limiar_3201.py` | as 2400 realizações de b = 1,07 em L = 3201, refeitas por outro algoritmo (Tabela 3.2) | sim | 10 a 20 min |
| `verif_alcance_3201.py` | o alcance máximo de 720 realizações do Teste 7, refeito por força bruta (Tabela 3.2) | sim | 10 a 20 min |
| `dinamica_local.py --validar 51 101 201` | as 117 600 realizações desses tamanhos, refeitas por ciclos locais (Tabela 3.2) | sim | ~6 min |
| `dinamica_local.py --indecisas` | as 282 de `diagnostico_indecisos.py`, refeitas por ciclos locais (Apêndice C) | sim | ~5 min |
| `verifica_eps0.py` | o dilema estrito contra o fraco (Seção 3.1) | sim | ~10 min |
| `periodos_atratores.py` | os períodos dos atratores (Seção 4.5) | sim | 5 a 20 min |
| `mecanismo_pareado.py` | os dois lados de 7/5 e 8/5; `--resumo` só relê o que gravou | sim, 2400 pares | ~30 min |
| `queima_incerteza.py`, `sobrevivencia_queima.py` | os expoentes da queima (Apêndice A) | sim | |
| `benchmark_engine.py` | o custo por passo (Seção 4.5), em `dados/benchmark_saida.txt` | sim | ~1 min |

`python rodar_verificacoes.py` executa sete deles em sequência (cerca de 1 h); com `--teste`, os mais demorados rodam numa versão
curta.

## O motor

`python engine_v2.py` simula com os parâmetros do topo do arquivo. As opções de imagem são:

| opção | efeito |
|---|---|
| `GERAR_FRAMES`, `FRAME_SKIP` | grava um quadro a cada `FRAME_SKIP` passos, com o tabuleiro e um painel de observáveis |
| `FRAME_FORMATO` | `'png'` (resolução `FRAME_DPI`) ou `'pdf'` (vetorial; com L até 100, cada sítio é um retângulo) |
| `GERAR_MAPA_QUIMICO` | grava, no início de cada realização, o estado final da queima, com a distância química de cada sítio |

Cooperador em azul, desertor em vermelho, buraco em preto; os sítios da estratégia invasora fora da colônia aparecem na versão
clara da cor. Com `VALIDACAO = True`, o código de cores é o do livro de Nowak (2006): azul, C que era C; vermelho, D que era D;
verde, C que era D; amarelo, D que era C.

Com `PROPORCAO_RANDOM_COOPERADORES = f > 0`, o motor começa com todos os sítios ativos cooperadores e sorteia, sem reposição,
round(N(1 - f)) desertores. Essa é a convenção de todas as rodadas com condição inicial aleatória.

`python engine_exemplos.py` grava, em `exemplos/`, um PDF por passo das estruturas das Figuras 2.12 a 2.16 e 4.2 e confere cada
uma antes de desenhar.

## Apêndice D: as versões anteriores e o diagnóstico

`diagnostico/` guarda, sem alterações, o programa do diagrama de fases da V3 (`diagnostico/v3/`) e o motor e o programa de
análise da V4 (`engine.py` e `plotter_fases_analise.py`).

- Figura D.1: `fig_D_01_diagrama_v3.py` lê as matrizes que a V3 gravou.
- Figura D.2: `python diagnostico/run_projeto_anterior.py` (alguns minutos) roda o motor da V4 com a configuração da época;
  depois, `fig_D_02_projeto_anterior.py` refaz as três análises.
- Figura D.3: `fig_D_03_diagnostico.py` lê `diagnostico/diag_s44.npz` e `diag_mu0_p0.npz`, gravados por `run_diag.py` e
  `run_mu.py`, e as pastas `v2_b1.2000_*`, gravadas por `run_v2.py`.

## Figuras do artigo

`python figuras_artigo.py` desenha, em inglês e nas larguras da revista, as figuras do artigo tirado da dissertação, com os
mesmos dados, em `../artigo_PRE/figs/`. Não regrava nenhuma figura da dissertação.
