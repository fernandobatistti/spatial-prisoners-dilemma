> Guia antigo, de 16/10/2026, guardado como registro. Os números de seções e tabelas são os da época. O guia atual é o
> `LEIA-ME.md`.

# Scripts de verificação (16/10/2026)

Estes scripts existem para que **todo número citado no texto saia de um programa salvo**. Cada
um cobre um trecho da dissertação cujos números vinham de análises feitas à parte e nunca
gravadas. Nenhum deles altera arquivo existente: todos só leem os dados e o motor e escrevem em
`resultados_verificacao/`.

## Como rodar

Copie os arquivos `.py` para `scripts_figuras/` (a pasta de `engine_v2.py`) e, nela:

    python rodar_verificacoes.py --teste     # ~5 min: confere que tudo roda
    python rodar_verificacoes.py             # ~1 h: a versão completa

Ao final é gravado `resultados_verificacao.zip` na mesma pasta. **Devolva esse arquivo.**
Os scripts também podem ser rodados um a um (a ordem abaixo é a do `rodar_verificacoes.py`).

Requisitos: os mesmos do restante da pasta (`numpy`, `scipy`, `pandas`, `numba`), e os JSON do
Experimento A em `limiar_dinamico_v3_moore1_eps1e-05_n09/`. Não precisam de LaTeX.

## Os scripts

| script | trecho do texto | o que faz | tempo |
|---|---|---|---|
| `tab_5_02_efeito_limiares.py` | Tabela 5.2 e §5.1.5 | compara os desfechos entre b consecutivos, semente a semente, a partir dos JSON do Exp. A; inclui o controle 1,225 × 1,24 e a faixa de p comum a cada par | segundos |
| `teste_sem_ajuste.py` | Ap. A, "Um teste sem ajuste"; Cap. 6 ("nove dos dez") | aplica quatro critérios declarados de "satura/decai" (razão ≥ 0,95; Wilson z = 1; 2σ; 1σ), com os indecisos tratados de forma coerente nas duas convenções | segundos |
| `verif_4_2_nucleos.py` | §4.2, "O destino se decide nos primeiros passos" | conta os cooperadores em t = 1, o instante de extinção e as sementes com um único núcleo 2×3 ou 3×3 (ou estado da sua evolução) em t = 2 ou 3 | ~10 s |
| `verif_razao_critica.py` | §5.2.1 (a conferência do critério contra o motor) | compara o critério b < k^/m^ com o motor, sítio a sítio, em 3 combinações (b, p) × 10 sementes × 40 passos | ~1 min |
| `periodos_atratores.py` | §4.4, "Períodos observados" | mede os períodos com detector por assinatura sem limite: (1) as 30 sementes da validação em cada b, L = 100; (2) com `--rede61`, o teste avulso L = 61 e 100, b = 1,15 e 1,24, sementes 1–20 | 5 a 20 min |
| `mecanismo_pareado.py` | Tabela 5.4; §5.2.2 (primeira divergência); §5.2.3 (compactação) | evolui o mesmo substrato com os dois b de cada lado de 7/5 e 8/5, sementes 2000–2399, L = 101; teste de McNemar exato, controle contra o Exp. A, classificação da primeira divergência e vizinhança dos cooperadores da frente no estado ancorado | 30 a 40 min, retomável |
| `verif_5_4_mutacao.py` | Ap. B, "Núcleos mínimos"; §5.4.1 e §5.4.3 | lê os JSON do experimento de mutação: horizonte por taxa, quantas realizações nuclearam em cada célula e quando, e a estacionariedade de ρ_C nas células da §5.4.3; com `--diagnostico`, refaz uma nucleação de μ = 10⁻³, L = 201 e descreve o aglomerado | s; ~1 min com `--diagnostico` |
| `rodar_verificacoes.py` | — | roda todos e grava o `.zip` | — |

`dados/benchmark_saida.txt` guarda a saída de `benchmark_engine.py` rodada pelo autor em
16/10/2026; é a fonte do parágrafo "Custo computacional" (§4.4).

## Dados que cada script exige

Todos procuram os dados em subpastas de `scripts_figuras/`. Se uma pasta estiver vazia, o
script para com uma mensagem `[ERRO] nenhum ... em <pasta>`; a solução é copiar os `.json`
da pasta de mesmo nome do repositório (`Github/`).

| script | pasta ou arquivo de dados | motor (Numba) |
|---|---|---|
| `tab_5_02_efeito_limiares.py`, `teste_sem_ajuste.py` | `limiar_dinamico_v3_moore1_eps1e-05_n09/` | não |
| `verif_4_2_nucleos.py` | `dados/resumo_validacao.csv` | não |
| `verif_razao_critica.py` | nenhum (refaz os substratos pelas sementes) | sim |
| `mecanismo_pareado.py` | `limiar_dinamico_v3_moore1_eps1e-05_n09/` (só para o controle) | sim |
| `periodos_atratores.py` | `dados/resumo_validacao.csv` | sim |
| `verif_5_4_mutacao.py` | `mutacao_v1_moore1_eps1e-05_n09/` | só com `--diagnostico` |
| `fig_5_07_08_evento_raro.py` (Γτ_a) | `evento_raro_v1_moore1_eps1e-05_n09/` e `mutacao_v1_moore1_eps1e-05_n09/` | não |

## Saídas

Em `resultados_verificacao/`:

- `tab_5_02_efeito_limiares.txt`, `teste_sem_ajuste.txt`, `verif_4_2_nucleos.txt`,
  `verif_razao_critica.txt`: o texto impresso por cada script.
- `periodos_atratores.txt` e `.json` (por semente: período, transiente, cooperadores finais).
- `mecanismo_pareado.txt` (resumo) e `mecanismo_pareado/<limiar>_p<p>.json` (por semente:
  desfechos, instantes, primeira divergência, estatística da frente).
- Com `--teste`, os arquivos dos dois scripts longos levam o sufixo `_teste`.

## Por que os números novos podem diferir dos do texto

As análises originais das §5.2.1–5.2.3 e do parágrafo "Períodos observados" não registraram a
amostra usada (quais sementes, quais p, quantos passos). Estes scripts fixam a amostra no
próprio código. Onde ela não coincidir com a original, os números mudam, e o texto passa a
citar os destes scripts. A Tabela 5.2 e os números da §4.2 já foram conferidos e devem sair
idênticos; a Tabela 5.4 deve sair idêntica se as 400 sementes originais forem 2000–2399, como
indicam as 200 primeiras.

## Depois

Quando os resultados forem incorporados ao texto, estes scripts entram no `LEIA-ME.md`
principal, nas legendas (`\codigo`) e no Apêndice E, e os que só servem de conferência podem ir
para uma subpasta `verificacoes/`.

## Histórico

- **16/10/2026, segunda versão de dois scripts** (depois da primeira rodada completa):
  - `teste_sem_ajuste.py`: corrigido um erro nos critérios `dif_2sigma` e `dif_1sigma`. Quando
    P_alc vale 1 nos dois tamanhos, sigma = 0 e a comparação estrita "< k sigma" classificava o
    ponto como "decai". Agora uma diferença menor ou igual a zero sempre "satura". Os critérios
    `razao_0.95` e `wilson_z1` não mudaram. Basta rodar o script de novo (segundos).
  - `mecanismo_pareado.py`: o resumo passou a mostrar também (i) quantas realizações têm ao
    menos uma retirada na primeira divergência e (ii) a vizinhança dos cooperadores da frente
    só nas sementes que ancoram dos dois lados do limiar (comparação pareada). Não há simulação
    nova: `python mecanismo_pareado.py --resumo` refaz o resumo a partir dos JSON (segundos).
- **17/10/2026, bloco B das correções:**
  - novo `verif_5_4_mutacao.py` (Ap. B e §5.4);
  - `fig_5_07_08_evento_raro.py` passou a imprimir Γτ_a = μ N_f φ τ_a em cada célula e taxa, e
    quantas células ficam abaixo de 0,1, 0,25 e 0,5 (nova seção ao fim de
    `evento_raro_tabela.txt`; figuras inalteradas);
  - `verificacoes_apendices.py`, seção A.5: passou a imprimir ε_max nos mesmos valores de b da
    Tabela A.1 (antes imprimia outra lista).
- **17/10/2026, bloco C:** acrescentada a tabela "Dados que cada script exige". Nenhum script
  mudou.
- **17/10/2026, observação das avalanches (§5.5.5):** `fig_5_07_08_evento_raro.py` ganhou a
  função `comparar_aval` e a seção "PREVISÃO COM O TEMPO DAS AVALANCHES" em
  `evento_raro_tabela.txt` (razão [n_esc/(μN_f) + φ τ_a n_esc] ÷ t_esc medido, célula a célula,
  com a mediana por taxa e a faixa entre células). A tabela passou a ser gravada em UTF-8.
  Figuras inalteradas.
