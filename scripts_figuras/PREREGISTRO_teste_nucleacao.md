# Pré-registro do teste do critério de nucleação (14/12/2026, 20h30, antes de qualquer realização deste teste)

Este pré-registro foi escrito e entregue antes de o Fernando rodar qualquer parte do teste.
- **O programa:** `teste_nucleacao.py`, que simula com `--processos N` e analisa com `--analise`.
- **Quando roda:** depois da Parte D do Teste 5, ou no outro computador. É uma rodada longa, e só começa
  com a confirmação dele.

## 1. Por quê

- **O critério.** Na Seção 5.4, a nucleação é o primeiro passo em que um aglomerado de cooperadores fora
  da colônia chega a nove sítios (`mutacao_v2.py`, S_NUCLEO = 9).
- **Ele não tem justificativa registrada.** Foi fixado numa conversa anterior, sem critério. Desde 14/12,
  a Seção 3.4.2 o apresenta como convenção.
- **O que depende dele:**
  - a Figura 5.11 (alcance antes de qualquer nucleação);
  - a Tabela 5.24 (tamanho dos núcleos ao nascer);
  - a contagem de nucleações do Apêndice B;
  - as frases da Seção 5.4.4 que leem essas duas.
- **O que o teste mede:** o quanto essas leituras mudam quando o critério é de 5 ou de 15 sítios.

## 2. O que roda

- **As realizações.** São as da varredura fina da Seção 5.4 em L = 101 (`mutacao_v2.py`, etapa fina),
  com as mesmas sementes e a mesma dinâmica:
  - b = 1,07, 1,45 e 1,55;
  - μ = 10⁻³, 3×10⁻³, 10⁻² e 3×10⁻²;
  - os p de `grade_fina.json`;
  - sementes s = 0 a 99 (100 das 400);
  - μ_C = μ_D;
  - até min(20 000, max(1000, 30/μ)) passos, ou até 5000 passos depois do alcance.
- **Os três critérios ao mesmo tempo.** Em cada realização, a primeira nucleação é registrada com 5, 9 e
  15 sítios, e também o nascimento do aglomerado que nucleou em cada critério. Só a contabilidade dos
  aglomerados muda. A dinâmica e os números aleatórios são os de `mutacao_v2.uma_rodada`.
- **Piloto de 14/12 (nesta máquina, um processo, L = 101).**
  - Desempenho: cerca de 2 ms por passo, de 1,8 s (1000 passos) a 19 s (8524 passos) por realização.
  - Conferência: em três realizações, o critério de 9 sítios reproduziu exatamente o
    `mutacao_v2.uma_rodada` (alcance, nucleação e nascimento).
  - Custo: cerca de 10 000 realizações, o que dá da ordem de 40 horas de processador aqui e de 3 a 12
    horas com 15 processos na máquina dele. O programa informa o número exato ao começar.

## 3. Pré-condições (se falharem, nada é lido)

- **Reprodução.** Com o critério de 9 sítios, cada realização reproduz exatamente o alcance, a nucleação
  e o nascimento gravados em `mutacao_v2_moore1_eps1e-05_n09/fina.jsonl`.
- **Coerência.** Quando existem, t_nuc(5) ≤ t_nuc(9) ≤ t_nuc(15). Isso vale por construção e serve para
  conferir o programa.

## 4. Grandezas e regras de decisão

**Grandezas.** São calculadas para cada par (b, μ), somando os p da grade.
- **R(S):** entre as realizações que alcançam L/2 − 1, a fração que alcança antes da primeira nucleação
  pelo critério S. É a grandeza da Figura 5.11.
- **Tamanho ao nascer:** o tamanho, ao nascer, do aglomerado que nucleou pelo critério S, em 1, 2, 3, 4 e
  5 ou mais sítios. É a grandeza da Tabela 5.24.
- **Fração com nucleação:** a fração das realizações que têm alguma nucleação pelo critério S.

**Regras.**
- **T1 (Figura 5.11).** O resultado é ROBUSTO se |R(5) − R(9)| ≤ 0,05 e |R(15) − R(9)| ≤ 0,05 em todos
  os (b, μ) com pelo menos 20 alcances. Caso contrário, é SENSÍVEL.
- **T2a.** A frase "nas duas taxas menores, ela coincide com P_alc: o alcance é sempre obra da frente"
  fica DE PÉ se R(S) ≥ 0,95 nos três critérios, em μ = 10⁻³ e 3×10⁻³, nos três b (com pelo menos 20
  alcances). Senão, a frase é corrigida.
- **T2b.** A frase "em 3×10⁻², em b = 1,07, quase todos [os alcances vêm depois de uma nucleação]" fica
  DE PÉ se R(S) ≤ 0,2 nos três critérios, em (1,07; 3×10⁻²). Senão, a frase é corrigida.
- **T3 (Tabela 5.24, o trio como núcleo típico).** O resultado é ROBUSTO se o trio continua o tamanho mais
  comum, com 5 e com 15 sítios, em todos os (b, μ) que reúnem duas condições:
  - pelo menos 20 núcleos em cada critério;
  - o trio é o mais comum com 9 sítios.

  Caso contrário, é SENSÍVEL.

## 5. Expectativas escritas antes (não são regras; servem para ver depois se eu errei)

- **Nas duas taxas menores,** a nucleação é rara. No Apêndice B, com 9 sítios, há 13 nucleações em 3600
  realizações em L = 101, b = 1,07 e μ = 10⁻³. Por isso, R ≈ 1 nos três critérios.
- **Com 5 sítios,** há mais nucleações, e mais cedo. R(5) fica abaixo de R(9) em 10⁻² e 3×10⁻². A chance
  de T1 dar SENSÍVEL, por alguma célula de 10⁻² ou 3×10⁻², é de cerca de 1/2.
- **Com 15 sítios,** o trio continua o tamanho mais comum ao nascer. Com 5, aumentam os nascimentos com um
  ou dois sítios, mas o trio continua o mais comum nas taxas menores.

## 6. O que entra no texto

- **Na Seção 5.4.4, seja qual for o resultado:** uma frase com os vereditos de T1 a T3. Onde R ou a
  distribuição de tamanhos mudarem, entram também os valores dos três critérios.
- **Nas ressalvas do Capítulo 6:** se a leitura depende do critério.
- **Correções:** se T2a ou T2b não se sustentar, a frase correspondente da 5.4.4 é corrigida.
- **Ordem:** primeiro na dissertação, com o programa citado; o artigo da mutação herda do texto.
