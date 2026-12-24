# Pré-registro do Teste 7: a frente que passou de r = 800 chega a r = 1599?

Escrito em 24/12/2026, antes de rodar qualquer realização com as sementes deste teste. Programas: `teste7.py` (roda, com a dinâmica de
`dinamica_local.py`) e `analise_teste7.py` (aplica estas regras), escritos com o Claude Opus 5.6 e publicados no mesmo commit que
este arquivo.

## 1. Por quê

- Em b = 1,29, a dissertação diz que a ponta de baixo do intervalo sem ajuste não está estabelecida: P_alc ainda cai de L = 1601 para
  3201 em p = 0,345 e 0,350, abaixo do cruzamento (0,3508).
- Essa queda compara duas amostras. A colônia só sente o tamanho da rede quando chega à borda. Alcançar a borda de L = 1601 (r = 799) e
  passar de r = 800 em L = 3201 têm, portanto, a mesma probabilidade, a menos de um sítio, e cada tamanho a estimou com 400
  substratos seus.
- O Teste 6 gravou o alcance máximo r de cada realização de L = 3201, e com ele a pergunta se faz dentro da mesma amostra: das frentes que
  passaram de r = 800, quantas chegam a r = 1599? Abaixo do limiar, essa razão tende a 1 quando r cresce. Acima dele, tende a 0. No
  limiar, uma transição contínua dá uma constante menor que 1; com os expoentes da percolação, 2^(-5/48) = 0,93.

## 2. O que já se sabe (de onde a pergunta nasceu)

O alcance máximo era exploratório no Teste 6. Com as sementes de lá (s = 0 a 399), n(1599)/n(800) deu, em `analise_teste6.txt`:

| b | ponto de baixo da grade | ponto de cima |
|---|---|---|
| 1,07 | p = 0,355: 346/346 | p = 0,360: 222/258 |
| 1,29 | p = 0,350: 318/318 | p = 0,355: 136/205 |
| 1,367 | p = 0,20: 359/359 | p = 0,21: 71/153 |
| 1,45 | p = 0,20: 364/364 | p = 0,21: 189/239 |
| 1,55 | p = 0,1325: 307/309 | p = 0,135: 137/198 |
| 1,633 | p = 0,145: 314/315 | p = 0,1475: 117/196 |

A regra 1 foi escrita depois de ver esses números. Por isso o teste usa sementes que não entraram neles.

## 3. O que se roda

L = 3201, 400 realizações por ponto, s = 400 a 799 (semente 2000 + s), que nenhum outro experimento usou nesse tamanho. Colônia de 9 x 9,
ciclos locais, teto de 100 000 passos. São 18 pontos: em cada b, os dois da tabela acima e um entre eles.

| b | p |
|---|---|
| 1,07 | 0,355; 0,3575; 0,360 |
| 1,29 | 0,350; 0,3525; 0,355 |
| 1,367 | 0,20; 0,205; 0,21 |
| 1,45 | 0,20; 0,205; 0,21 |
| 1,55 | 0,1325; 0,134; 0,135 |
| 1,633 | 0,145; 0,146; 0,1475 |

## 4. O que espero (escrito antes; serve para ver depois se eu errei)

- Os seis pontos de baixo saturam, e os seis de cima decaem.
- Dos seis pontos do meio, dois ficam abaixo do cruzamento e da estimativa de ponto e devem saturar: p = 0,3575 em b = 1,07 e 0,205 em
  1,45. Os outros quatro ficam dentro da barra da estimativa de ponto, e não há previsão para eles.

## 5. Regras de decisão

**Regra 1, cada ponto.** n(r) é o número de realizações cujo alcance máximo chegou a r. A razão n(1599)/n(800) vem com o intervalo
exato de 95% (Clopper-Pearson, bilateral). O ponto satura se o intervalo fica todo em 0,95 ou acima, decai se fica todo abaixo de 0,95 e
não decide nos outros casos. O corte de 0,95 é o da razão no teste sem ajuste (Apêndice A) e fica acima do valor que a percolação daria
no limiar. As indecisas contam como não alcance, como em todas as estimativas. Onde houver, a regra é refeita com todas elas chegando
à borda; se o veredito mudar, ele vale só para o teto de 100 000 passos, e o texto diz isso.

**Regra 2, cada b.** O limiar fica entre o maior p que satura e o menor que decai, se todos os que saturam estiverem abaixo de todos os
que decaem. Se a ordem não se mantiver, ou se faltar um dos dois, não há casa, e o texto diz por quê.

**Regra 3, b = 1,29.** Se p = 0,350 satura, a ponta de baixo do intervalo sem ajuste passa a estar estabelecida, e a ressalva sai do
texto, com a referência a este teste. Se decai, o texto passa a dizer que o limiar fica abaixo de 0,350 e que o cruzamento não é uma
estimativa inferior ali. Se não decide, a ressalva fica.

**O que não muda.** O cruzamento, a cota, a extrapolação e a estimativa de ponto não são trocados por este teste. O teto não aumenta, e
não se acrescentam sementes nem pontos depois de ver o resultado.

## 6. O que entra no texto, qualquer que seja o resultado

A tabela dos 18 pontos e o veredito de cada um, na dissertação e, resumidos, no artigo; os números do Teste 6 ao lado, ditos
exploratórios; as previsões erradas, ditas como erradas; e o registro do Apêndice F.

## 7. Custo

Cerca de 70 h de processador pelos pilotos do Teste 6, isto é, perto de 2 h no Ryzen 9 9950X. Até 1 GB de memória por processo.
