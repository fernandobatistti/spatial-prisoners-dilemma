# Scripts das figuras

Cada figura da dissertação tem um script com o **número da figura no nome**:
`fig_<capítulo>_<número>_<assunto>.py`. Todos importam `estilo.py` (paleta, tipografia,
tamanho final na página) e gravam em `../figuras/`, a pasta lida pelo LaTeX.

    python gerar_figuras.py            # refaz todas as figuras
    python gerar_figuras.py 2_1 5_0    # só as que casam com os trechos dados
    python gerar_figuras.py evento     # idem

Dependências: `numpy`, `scipy`, `matplotlib` com LaTeX instalado (as figuras usam `usetex`),
`pandas` (Fig. 4.1 e D.1) e `sympy` (só `verificacoes_apendices.py`). Nenhum script de
figura depende do Numba: os que simulam usam `nucleo_numpy.py`, equivalente passo a passo ao
motor com a regra de imitar o melhor (`K_FERMI = 0` no motor).

## Figura -> script -> arquivo

| figura | script | arquivo gerado | tempo |
|---|---|---|---|
| 2.1 campo médio | `fig_2_01_campo_medio.py` | `campo_medio.pdf` | s |
| 2.2 simplex e fluxo do replicador | `fig_2_02_simplex.py` | `figura_simplex.pdf` | s |
| 2.3 replicador no DP | `fig_2_03_replicador.py` | `replicador_dp.pdf` | s |
| 2.4 vizinhanças | `fig_2_04_vizinhancas.py` | `vizinhancas.pdf` | s |
| 2.5 contorno periódico | `fig_2_05_06_contornos.py` | `Figura_Toroide.pdf` | s |
| 2.6 contorno de parede | `fig_2_05_06_contornos.py` | `Figura_Parede.pdf` | (mesmo) |
| 2.7 imitar o melhor | `fig_2_07_08_regras_imitacao.py` | `Figura_Imitate_Best.pdf` | s |
| 2.8 regra de Fermi | `fig_2_07_08_regras_imitacao.py` | `Figura_Regra_Fermi.pdf` | (mesmo) |
| 2.9 esquemas de atualização | `fig_2_09_atualizacao.py` | `sincrono_assincrono_real.pdf` | s |
| 2.10 tipos de comparação de ganhos | `fig_2_10_comparacoes.py` | `comparacoes_ganhos.pdf` | s |
| 2.11 limiares k/m | `fig_2_11_limiares_km.py` | `limiares_km.pdf` | s |
| 2.12 desertor único | `fig_2_12_16_estruturas.py` | `estrutura_desertor_unico.pdf` | ~30 s |
| 2.13 fractal dinâmico (caleidoscópio) | `fig_2_12_16_estruturas.py` | `estrutura_caleidoscopio.pdf` | (mesmo) |
| 2.14 invasão e cruz diagonal | `fig_2_12_16_estruturas.py` | `estrutura_invasao_cruz.pdf` | (mesmo) |
| 2.15 caminhante | `fig_2_12_16_estruturas.py` | `estrutura_caminhante.pdf` | (mesmo) |
| 2.16 big bang | `fig_2_12_16_estruturas.py` | `estrutura_big_bang.pdf` | (mesmo) |
| 2.17 conectividade de von Neumann e de Moore | `fig_2_17_21_percolacao.py` | `conectividade.pdf` | ~2 min* |
| 2.18 aglomerados de Moore | `fig_2_17_21_percolacao.py` | `aglomerados_moore.pdf` | (mesmo) |
| 2.19 parâmetro de ordem e tamanho médio | `fig_2_17_21_percolacao.py` | `parametro_ordem.pdf` | (mesmo) |
| 2.20 comprimento de correlação | `fig_2_17_21_percolacao.py` | `comprimento_correlacao.pdf` | (mesmo) |
| 2.21 probabilidade de cruzamento e colapso | `fig_2_17_21_percolacao.py` | `cruzamento_percolacao.pdf` | (mesmo) |
| 2.22 distância química (rede inteira, janela, camadas) | `fig_2_22_distancia_quimica.py` | `distancia_quimica.pdf` | ~2 min* |
| 2.23 queima passo a passo | `fig_2_23_queima.py` | `queima_passos.pdf` | s |
| 2.24 ganhos na fronteira (frente reta, buracos, reentrância, saliência) | `fig_2_24_ganhos_frente.py` | `ganhos_frente.pdf` | s |
| 2.25 força local na frente | `fig_2_25_forca_frente.py` | `forca_local_frente.pdf` | ~2 min* |
| 2.27 os dois limiares e os três regimes (eixo) | `fig_2_27_28_limiares.py` | `limiares_eixo.pdf` | s |
| 2.28 uma realização em cada regime | `fig_2_27_28_limiares.py` | `limiares_exemplos.pdf` | s |
| 2.29 percolação direcionada (regra e estado absorvente) | `fig_2_29_percolacao_direcionada.py` | `percolacao_direcionada.pdf` | s |
| 2.30 espalhamento da queima (6000 realizações) e expoente efetivo | `fig_2_30_espalhamento_queima.py` | `espalhamento_queima.pdf` | ~6 min* |
| 3.1 observáveis da colônia | `fig_3_01_observaveis.py` | `observaveis_colonia.pdf` | ~1 min* |
| 4.1 validação (Nowak–May), 300 sementes por b, e tamanho finito (c a e) | `fig_4_01_validacao_nowak.py` (lê `validacao_ampliada/validacao_300.csv` e `tamanho_300.csv`) | `validacao_rho_b.pdf` | s |
| 4.2 três sementes da validação | `fig_4_02_aleatoria.py` | `validacao_aleatoria.pdf` | ~10 s |
| Tabelas 4.2 a 4.7 (desfechos, tamanho finito, leituras da Fig. 9.2, b = 1,70, períodos, custo) | `tab_4_tabelas.py` (lê `validacao_ampliada/`, `resultados_verificacao/periodos_atratores.json` e `dados/benchmark_saida.txt`) | só imprime, em LaTeX | s |
| 4.7 controle balístico | `fig_4_07_controle_balistico.py` (lê `validacao_ampliada/balistico/`) | `controle_balistico.pdf` | s |
| B.1 e B.2 ganhos dos pequenos aglomerados | `fig_B_01_02_ganhos.py` | `ganhos_desertor_unico.pdf`, `ganhos_aglomerado_3x3.pdf` | s |
| 5.1 probabilidade de alcance | `fig_5_01_03_limiar_dinamico.py` | `analise_3_alcance.pdf` | ~2 min |
| 5.2 convergência das cotas | `fig_5_01_03_limiar_dinamico.py` | `analise_1_convergencia_L.pdf` | (mesmo) |
| 5.3 diagrama p\*_c(b) | `fig_5_01_03_limiar_dinamico.py` | `analise_2_diagrama_pc_b.pdf` | (mesmo) |
| 5.4 razões críticas | `fig_5_04_razoes_criticas.py` | `mecanismo_1_razoes.pdf` | s |
| 5.5 frente contra queima | `fig_5_05_frente_queima.py` | `espalhamento_1_series.pdf` | s |
| Seção 5.3.3: o expoente de espalhamento nos três degraus | `fig_5_05b_expoente_espalhamento.py` (lê `espalhamento_rmedio_b*_moore1_n09/`, gerados por `espalhamento_rmedio.py --b …`) | `espalhamento_3_expoente.pdf` | s |
| Seção 5.4: alcance com mutação, diagrama da nucleação, colapso em μt, tabelas | `fig_5_06_mutacao_v2.py` (lê `mutacao_v2_moore1_eps1e-05_n09/`, gerado por `mutacao_v2.py`) | `mutacao_v2_alcance.pdf`, `mutacao_v2_diagrama.pdf`, `mutacao_v2_colapso.pdf` | s |
| Seção 5.5: grandezas locais, avalanches, teste do culpado, tamanho, teste decisivo | `fig_5_07_evento_raro_v2.py` (lê `final_55_moore1_eps1e-05_n09/`, gerado por `final_55.py`, e `mutacao_v2_…`) | `raro_v2_locais.pdf`, `raro_v2_avalanches.pdf`, `raro_v2_decisivo.pdf` | 3 a 5 min |
| Seção 5.5: a mutação que encolhe a colônia | `fig_5_07b_mutacao_encolhe.py` (refaz uma realização) | `raro_v2_encolhe.pdf` | ~1 min |
| Seção 5.4: o nascimento de um núcleo | `fig_5_06b_nucleo.py` (refaz uma realização) | `mutacao_v2_nucleo.pdf` | ~1 min |
| A.1 redes complementares | `fig_A_01_05_percolacao.py` | `redes_complementares.pdf` | ~15 s* |
| A.2 dimensão por escala (segmento, quadrado, cubo) | `fig_A_01_05_percolacao.py` | `dimensao_escala.pdf` | (mesmo) |
| A.3 fractais determinísticos (Koch, Sierpinski) | `fig_A_01_05_percolacao.py` | `fractais_deterministicos.pdf` | (mesmo) |
| A.4 massa contida no raio r | `fig_A_01_05_percolacao.py` | `massa_raio.pdf` | (mesmo; usa o cache da Fig. 2.20) |
| A.5 massa do maior aglomerado contra L | `fig_A_01_05_percolacao.py` | `massa_tamanho.pdf` | (mesmo) |
| A.6 cone de luz da invasão | `fig_A_06_cone_luz.py` | `cone_luz.pdf` | s |
| A.7 regimes da frente reta | `fig_A_07_regimes_frente.py` | `regimes_frente.pdf` | s |
| Figs. 5.5 e 5.6, um avanço real e o mesmo substrato dos dois lados de 8/5 | `fig_5_04b_decisao_local.py` (refaz as realizações do catálogo) | `decisao_avanco.pdf`, `par_8_5.pdf` | s |
| Tabela da retirada local (Seção 5.2.3) | `busca_canal_retirada.py` (função `estatisticas`) | só imprime | ~2 min |
| Tabela de que lado caem os buracos (Seção 5.2.2) | `buracos_fronteira.py` | só imprime | ~10 min |
| Fig. 5.1(a), varredura grosseira | `fig_5_01_03_limiar_dinamico.py` (lê `varredura_grosseira/varredura_grosseira.csv`, gerado por `varredura_grosseira.py`, ~10 a 30 min em paralelo) | `analise_3_alcance.pdf` | s |
| Território contra p e os cruzamentos (Ap. A.11.3.1) | `fig_A_territorio_cruzamento.py` (lê os dados do experimento do limiar) | `territorio_cruzamento.pdf` | s |
| Exemplo do ajuste não linear (Ap. A) | `verif_ajuste_nao_linear.py` | só imprime | s |
| D.1 diagrama de fases da V3 | `fig_D_01_diagrama_v3.py` | `diagrama_v3.pdf` | s (dados da V3) |
| D.2 análises da V4 | `fig_D_02_projeto_anterior.py` | `projeto_anterior.pdf` | s (depois de `diagnostico/run_projeto_anterior.py`) |
| D.3 diagnóstico | `fig_D_03_diagnostico.py` | `diagnostico_semente44_L201.pdf` | s (dados externos) |

\* só na primeira vez: os scripts que simulam guardam o resultado em `dados_*.json`/`.npz`
junto com os parâmetros usados, e só recalculam se algum parâmetro mudar.

Os números das figuras podem mudar se o texto ganhar figuras novas; nesse caso, basta
renomear o script. O nome do **arquivo gerado** é o que o LaTeX usa e não deve mudar.

## Números que os scripts imprimem

Além da figura, cada script imprime os números que o texto cita a partir dela:

| script | imprime |
|---|---|
| `fig_A_06` | cooperadores e sítios da camada ell = t em cada instante da Fig. A.6 (confere que a colônia não sai do cone) |
| `fig_A_01_05` | M(r) nos discos da Fig. A.4a; razões <M(2r)>/<M(r)> (Tabela A.3); M(L) e d_f (Tabela A.4) |
| `fig_2_17_21` | massas e chi do exemplo da Fig. 2.17; picos de chi; densidades da Fig. 2.20; dispersão entre tamanhos antes e depois do colapso (A.7.3) |
| `fig_2_22` | d_min medido (Seção 2.5.1, Apêndice A.8.5) |
| `fig_2_23` | N_queima(t) da Fig. 2.23c e o valor sem buracos; confere N_cam e N_queima exatos (Apêndice A.8.1) |
| `fig_2_24` | confere as condições da Fig. 2.24 (5>3b, 3b>8, 4<3b, 4>2b, 7>5b, 4b>6) |
| `fig_2_26` | densidade inicial, passos e fração final ativa das duas condições iniciais |
| `fig_2_30` | expoentes η, δ e de R² da queima; expoente efetivo α_eff(t) |
| `fig_A_07` | avanços e recuos na janela, em cada caso da Fig. A.7 |
| `fig_3_01` | N_col, R², R_g², ℓ_max, alcance da legenda da Fig. 3.1 |
| `fig_4_01` | ρ_C médio, fração de sementes extintas, média ± EP das sobreviventes (Seção 4.2) |
| `fig_5_01_03` | Tabela 5.1 (grava também `analise_tabela.txt` na pasta de dados) |
| `fig_5_04` | Tabela 5.3 |
| `fig_5_05` | Tabela 5.4 e velocidades da Seção 5.3 |
| `fig_5_06` | P(escape antes da nucleação) por (p, μ) |

## Catálogo das razões com 1000 sementes (`mecanismo_1000_paralelo.py`)

O `mecanismo_fronteira.py` gravou 100 sementes por ponto; o `mecanismo_1000_paralelo.py` completou até 1000, em paralelo, nos mesmos JSON e na ordem das sementes (`--conferir` refaz algumas e compara). 10 800 realizações novas.

## Experimento A com 400 sementes (`limiar_400_paralelo.py`)

O `varredura_limiar_dinamico.py` gravou o experimento com 400, 200, 100 e 50 sementes em L = 51, 101, 201 e 401; o `limiar_400_paralelo.py` completou todos os pontos até 400 sementes, em paralelo, nos mesmos JSON e na ordem das sementes (as antigas não mudam; `--conferir` refaz algumas e compara). Na máquina do autor: 83 300 realizações, 12,4 h. O `N_SEMENTES` do script original já está em 400 para todos os L.

## Validação ampliada do Cap. 4 (`validacao_ampliada.py`)

`python validacao_ampliada.py` roda, pelo próprio motor, todas as medidas do Cap. 4 que precisam
de muitas sementes, e grava em `validacao_ampliada/` (retomável; `--teste` roda com poucas
sementes; uma parte por vez: `python validacao_ampliada.py b170`):

| parte | saída | usada em |
|---|---|---|
| `conferencia` | `conferencia.txt` | reproduz 15 sementes da validação antiga, semente a semente |
| `validacao` | `validacao_300.csv` | Fig. 4.1 e Seção 4.2 (300 sementes por b) |
| `b170` | `b170_1000.csv` | Seção 4.3, painel de b = 1,70 (1000 sementes, 50 % e 90 %) |
| `tabela42` | `tabela42_100.csv` | Tabela 4.2 (100 sementes por célula) |
| `caminhante` | `caminhante.txt` | Seção 4.1.2 |
| `balistico` | `balistico/` | Fig. 4.7 e Seção 4.4 |
| `equivalencia` | `equivalencia.txt` | Seção 4.5 (núcleos bit a bit e os três avisos) |
| `tamanho` | `tamanho_300.csv` | Seção 4.2, tamanho finito (b = 1,55 e 1,65; L = 50, 100, 200 e 400; 300 sementes em cada L) |

Na máquina do autor, com 16 *threads*, leva de 15 a 40 minutos.
A parte `tamanho` leva mais 30 a 60 minutos (cada realização em L = 400 leva uns 40 s).

**Condição inicial aleatória (para reproduzir sementes):** com `PROPORCAO_RANDOM_COOPERADORES`
= f > 0, o `engine_v2.py` começa com todos os sítios ativos cooperadores e sorteia, sem
reposição, round(N (1 - f)) desertores. Isso não depende de `ESTRATEGIA_MAR` nem de
`ESTRATEGIA_INVASOR`, e é a convenção de todas as rodadas com condição inicial aleatória da
dissertação: a mesma semente dá a mesma realização em qualquer programa. (Até a rodada 22, o
motor sorteava a estratégia *invasora*, e o resultado dependia de MAR e INVASOR; a mudança não
altera nenhum dado gravado.)

## Validação contra o Capítulo 9 de Nowak (2006) (`fig_4_03_06_nowak_livro.py`)

`python fig_4_03_06_nowak_livro.py` (ou só algumas: `python fig_4_03_06_nowak_livro.py fig9_2 fig9_12`)
configura o **próprio motor** (`engine_v2.py`) para cada figura do capítulo do livro, roda,
lê o que ele grava (CSV e os estados pedidos em `SALVAR_ESTADOS_EM`) e confere, por programa,
o que o livro afirma sobre cada figura, com a página. O motor roda com `VALIDACAO = True`,
o código de cores do livro (azul C que era C, vermelho D que era D, verde C que era D, amarelo
D que era C). Com `--quadros`, o motor grava também os seus quadros em PDF. Cerca de 1 min.

| no texto | figura do livro | PDF |
|---|---|---|
| Fig. 4.3 e Tab. 4.2 | 9.2 (p. 150-151), com a sensibilidade à condição inicial | `nowak_fig9_2.pdf` |
| Fig. 4.4 | 9.7 (p. 158) | `nowak_fig9_7.pdf` |
| Fig. 4.5 | 9.10 e 9.11 (p. 161) | `nowak_fig9_10_11.pdf` |
| Fig. 4.6 | 9.12 (p. 163), von Neumann | `nowak_fig9_12.pdf` |
| (conferidas, não no texto) | 9.3, 9.4, 9.6, 9.8, 9.9 e o caso b = 1,90 | `nowak_fig9_3.pdf` etc. |

Saídas: os PDFs em `figuras/`, o que o motor grava em `nowak_livro/<figura>/` e o relatório
das conferências em `resultados_verificacao/nowak_livro.txt`.

## Quadros de uma simulação (`engine_v2.py`)

Rodado diretamente (`python engine_v2.py`), o motor simula com os parâmetros do topo do
arquivo. Opções de saída:

| opção | efeito |
|---|---|
| `GERAR_FRAMES`, `FRAME_SKIP` | grava um quadro a cada `FRAME_SKIP` passos, com o tabuleiro e um painel de observáveis |
| `FRAME_FORMATO` | `'png'` (imagem, resolução `FRAME_DPI`) ou `'pdf'` (vetorial: com L ≤ 100, cada sítio é um retângulo) |
| `GERAR_MAPA_QUIMICO` | grava, no início de cada realização, `mapa_quimico_L{L}`: o estado final da queima a partir da colônia inicial, com a distância química de cada sítio (cores claras perto, como nas Figs. 2.22 e 3.1) |

Cores: cooperador azul, desertor vermelho, buraco preto; sítios da estratégia invasora fora
da colônia na versão clara da cor da estratégia (azul-claro ou vermelho-claro). A legenda
mostra só as classes que podem aparecer.

## Quadros passo a passo das estruturas (`engine_exemplos.py`)

`python engine_exemplos.py` grava, em `exemplos/`, um PDF vetorial por instante, numa pasta
por estrutura (`desertor_unico/b_1.10`, `b_1.30`, `b_1.50`, `caleidoscopio`, `invasao`, `cruz_diagonal`, `caminhante`,
`big_bang` e `aleatoria/<destino>_semente_<n>`), além dos painéis das Figuras 2.12–2.16 e
4.2. Antes de desenhar, confere cada estrutura (sequências do desertor único, passo do
caminhante, números do big bang, simetria do caleidoscópio, fração estacionária das três
sementes). Opções: nomes das estruturas para rodar só algumas, `--sem-quadros`,
`--sem-paineis`, `--png` e `--saida PASTA`.

Outras verificações: `verificacoes_apendices.py` (Apêndices A e B; `python
verificacoes_apendices.py A5`, por exemplo, roda só uma seção) e `sobrevivencia_queima.py`
(δ da queima, Apêndice A.8.3).

## Dados

| pasta | gerada por | usada por |
|---|---|---|
| `limiar_dinamico_v3_moore1_eps1e-05_n09/` | `varredura_limiar_dinamico.py` | Figs. 5.1–5.3 |
| `mecanismo_v1_moore1_eps1e-05_n09/` | `mecanismo_fronteira.py` | Fig. 5.4 |
| `espalhamento_v1_b1.0700_moore1_n09/` | `espalhamento_frente.py` | Fig. 5.5 |
| `mutacao_v1_moore1_eps1e-05_n09/` | `varredura_mutacao.py` | versão anterior; só a conferência de `mutacao_v2.py` a usa |
| `mutacao_v2_moore1_eps1e-05_n09/` | `mutacao_v2.py` | Seção 5.4 |
| `evento_raro_v1_moore1_eps1e-05_n09/` | `evento_raro.py` | Figs. 5.7 e 5.8 |
| `dados/resumo_validacao.csv` | `resumo_validacao.py` | Fig. 4.1 |

Os `.json` de cada pasta acima precisam estar presentes para os scripts `fig_5_*` e de
verificação rodarem. Se faltarem, copie-os da pasta de mesmo nome do repositório (`Github/`).

Os programas de experimento (`varredura_*.py`, `mecanismo_fronteira.py`,
`espalhamento_frente.py`, `evento_raro.py`) rodam junto com `engine_v2.py` e também gravam
figuras **de trabalho** dentro das próprias pastas de dados. Essas não são as da
dissertação; as da dissertação são sempre as dos scripts `fig_*.py`.

## Tabelas e números sem figura (verificações)

Os números do texto que não acompanham uma figura saem destes programas; cada um grava o que
imprime em `resultados_verificacao/`. Detalhes em `LEIA-ME_verificacoes.md`.

    python rodar_verificacoes.py --teste   # confere que tudo roda (~5 min)
    python rodar_verificacoes.py           # versão completa (~20 min nesta máquina)

| trecho do texto | script | simula? | tempo |
|---|---|---|---|
| Tabela 5.2 | `tab_5_02_efeito_limiares.py` | não (lê o Exp. A) | s |
| Ap. A, "Um teste sem ajuste"; Cap. 6 | `teste_sem_ajuste.py` | não (lê o Exp. A) | s |
| Seção 4.2, "O destino se decide nos primeiros passos" | `verif_4_2_nucleos.py` | sim (`nucleo_numpy.py`) | ~10 s |
| Seção 5.2.1, conferência do critério contra o motor | `verif_razao_critica.py` | sim (motor) | ~1 min |
| Tabela 5.4; Seções 5.2.2 e 5.2.3 | `mecanismo_pareado.py` | sim (motor, 2400 pares) | ~15 min, retomável |
| Seção 4.5, "Períodos observados" | `periodos_atratores.py` | sim (motor) | ~5–10 min |
| Ap. B (nucleação); §5.4.1 e §5.4.3 (horizontes, estacionariedade) | `verif_5_4_mutacao.py` | não (lê o Exp. B); `--diagnostico` simula um evento | s / ~1 min |
| Seção 4.5, "Custo computacional" | `benchmark_engine.py` -> `dados/benchmark_saida.txt` | sim | ~1 min |

## Apêndice D: as versões anteriores deste trabalho e o diagnóstico (`fig_D_01` a `fig_D_03`)

A pasta `diagnostico/` guarda o que veio das versões anteriores do programa, **sem alterações**:

- `diagnostico/v3/`: o programa do diagrama de fases da V3 (`Estatística - Diagrama de Fases.py`)
  e as matrizes e figuras que ele gravou (`Experimento_Diagrama_Fase_Mut_*/`);
- `diagnostico/engine.py` e `diagnostico/plotter_fases_analise.py`: o motor e o programa de
  análise da V4.

**Figura D.1** (`diagrama_v3.pdf`), o diagrama de fases da V3: `python fig_D_01_diagrama_v3.py`.
Lê as matrizes de μ = 0 e μ = 0,001 que a V3 gravou (L = 100, colônia 9 × 9, 1000 passos, 50
realizações por ponto) e sobrepõe o p*_c(b) do Capítulo 5 (`limiar_dinamico_v3_.../analise_resumo.json`).
Não simula nada. Imprime as fronteiras da V3 usadas no texto (0,366; 0,207; 0,139).

**Figura D.2** (`projeto_anterior.pdf`), as análises da V4:

1. `python diagnostico/run_projeto_anterior.py` (alguns minutos): roda o `engine.py` da V4 com a
   configuração da época (L = 201, semente 44, b = 1,2, Moore, fração de buracos 0,407254,
   μ_C = μ_D = 1e-4, ε = 0,01, colônia 9 × 9, 20000 passos) e depois o plotter da V4, que grava
   as figuras da época em `diagnostico/b1.20_mutC0.0001_..._toroide/analise/`;
2. `python fig_D_02_projeto_anterior.py`: lê a série gravada pelo motor da V4, refaz as três
   análises com as mesmas regras do plotter (na série inteira e nos seus primeiros 4000 passos),
   desenha a figura e imprime os números do texto e as conferências de que a trajetória é a
   mesma do `engine_v2` e a dos dados da Figura D.3. Precisa do pacote `powerlaw`.

**Figura D.3** (`diagnostico_semente44_L201.pdf`), o diagnóstico, precisa de:

1. `python diagnostico/run_diag.py` (semente 44, L = 201, 20000 passos) -> `diagnostico/diag_s44.npz`;
2. `python diagnostico/run_mu.py 0 300 0.0` -> `diagnostico/diag_mu0_p0.npz`;
3. o `engine_v2.py` com semente 44, L = 201, `STEPS = 20000`, `b = 1.2`, `EPSILON_P = 0.01`,
   `PROPORCAO_RANDOM_BURACOS = 0.407254` e μ = 0, 1e-5, 1e-4, 1e-3 (`python diagnostico/run_v2.py`);
   aponte `PASTA_V2` para onde ficaram as pastas `v2_...`.

`fig_D_03_diagnostico.py` imprime os números citados no texto (o fator 13 do R_g² antigo, as
quedas da massa rastreada no platô).

## Pasta `scripts_antigos/`

Scripts anteriores ao módulo de estilo. Nenhuma figura da dissertação depende deles; os que
geravam figuras usadas foram reescritos como `fig_2_01` a `fig_2_09`.
