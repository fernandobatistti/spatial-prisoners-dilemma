# Pré-registro: o teste sem ajuste com o par de tamanhos (1601, 3201)

Escrito em 22/12/2026, às 23h (horário de Brasília), antes de eu olhar as contagens de L = 3201 que o teste usa.

## Por que
O revisor A da rodada 2 (Claude Opus 5.6, item G1) e o revisor B2 (Claude Sonnet 5.6, item 3.1) apontaram que o teste sem
ajuste do Apêndice A (A.11.3, Tabela A.9) e do Ap. B do artigo usa o par (801, 1601) em b = 1,07 e 1,29, e que os dados de
L = 3201 (Teste 5, Parte D, completos desde 18/12) não entraram nele. Já conheço as contagens que o revisor A deduziu das
meias alturas gravadas (b = 1,07: p = 0,360 com 222 de 400 em L = 3201, p = 0,365 com 4; b = 1,29: p = 0,350 com 318,
p = 0,355 com 136) e as que o B2 diz ter simulado com código próprio, que não vi. Este registro fixa como o teste é feito e
como o resultado entra no texto, qualquer que seja.

## O que se roda
Nada novo é simulado: só se leem os dados gravados.
- **Dados:** os da Tabela 5.1, montados por `analise_teste5.carregar(com_t5=True)`, nos seis valores de b com sete tamanhos
  (1,07; 1,29; 1,367; 1,45; 1,55; 1,633).
- **Par:** L = 1601 e 3201, na grade comum do par (os p da grade de 3201 que também existem em 1601), com as 400
  realizações válidas nos dois tamanhos.
- **Tetos:** os das estimativas, 12 000 passos em 1601 e 24 000 em 3201.
- **Critérios:** os quatro de `teste_sem_ajuste.py`, sem mudança: razão ≥ 0,95; intervalos de Wilson (z = 1) que se
  sobrepõem; queda menor que 2σ; queda menor que 1σ (σ² = P1(1−P1)/n1 + P2(1−P2)/n2); se P(1601) = 0, o ponto decai.
- **Convenções:** indecisos como não alcance (a da Tabela 5.1, principal) e como alcance.
- **Código:** a função `sem_ajuste` de `analise_testes_degraus.py`, a mesma da Tabela A.10, chamada com o par (1601, 3201).
- **Saída:** para cada b, critério e convenção, o último p que satura e o primeiro que decai, e se a classificação é
  monotônica. Os números vão primeiro para a dissertação (A.11.3, por um programa novo, `teste_sem_ajuste_3201.py`, que só
  chama essa função), e depois para o artigo.

## Como o resultado entra no texto, qualquer que seja
1. O par (1601, 3201) passa a ser o resultado do teste em A.11.3 e no artigo (IV.B, VI.A, VII e Ap. B). O do par (801, 1601)
   fica registrado como o resultado com os tamanhos de antes.
2. "P∞(0,360) perto de 0,69" e "separação menor que 0,01" ficam só se o par novo classificar p = 0,360 como saturado nos
   quatro critérios, na convenção principal, em b = 1,07. Se não, saem.
3. "O teste põe o limiar entre 0,360 e 0,365" passa a dizer o que o par novo disser, em cada b em que houver intervalo.
4. Onde o último ponto que satura ficar abaixo do cruzamento usado como ponta de baixo do intervalo sem ajuste, o texto dirá
   que os dois diagnósticos sem ajuste discordam naquele b. Trocar a ponta de baixo do intervalo (proposta do revisor A) muda
   o resultado principal: é decisão do Fernando, depois de ver este resultado, e o texto dirá que ela foi tomada depois.
5. Nenhum número de L = 3201 entra no artigo antes de entrar na dissertação.

## Nota de 22/12/2026, depois do teste (acrescentada; o registro acima não mudou)
- Correção do horário: pelo registro do Projeto, este texto foi gravado às 22h39, e não às 23h, como diz a primeira linha;
  o teste rodou depois disso.
- O programa `teste_sem_ajuste_3201.py` não chama `sem_ajuste` diretamente: repete a mesma lógica, com os mesmos critérios
  importados de `teste_sem_ajuste.py`, para escrever p com quatro casas (a grade de 3201 tem passos de 0,005 e 0,0025).
  Os vereditos da convenção principal são os mesmos da função.
- Na convenção alternativa, em b = 1,29, o primeiro ponto da grade já decai em três critérios e um ponto da cauda satura;
  o programa diz isso por extenso, e não "sem intervalo".
- Decisão do Fernando, tomada depois de ver o resultado (22/12, 22h52): não redefinir a ponta de baixo do intervalo sem
  ajuste; dizer que, em b = 1,29, ela não está estabelecida.
