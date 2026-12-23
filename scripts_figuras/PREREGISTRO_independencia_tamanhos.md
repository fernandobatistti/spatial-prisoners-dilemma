# Pré-registro: os tamanhos de rede são independentes entre si?

Escrito em 16/12/2026, antes de o programa `verif_independencia_tamanhos.py` ler os dados da varredura
fina. O programa foi testado só com dados sintéticos.

## Por quê

A realização s usa a semente 2000 + s em todos os tamanhos. Em cada tamanho, os buracos são os primeiros
N_h sítios de uma ordem aleatória dos L² sítios, e a ordem muda com L. O texto trata os tamanhos como
amostras independentes: o bootstrap reamostra cada tamanho por conta própria (Apêndice A.11.3), e a
Eq. 3.6 soma em quadratura as meias larguras da medida e da previsão.

Em 16/12, refazendo o sorteio com as mesmas chamadas do programa (sementes 2000 a 2399, p = 0,36),
apareceu um detalhe. Na mesma posição em relação ao centro, um buraco de um tamanho é buraco do tamanho
vizinho em 36% dos casos, que é o acaso. Em volta da colônia, a fração de buracos de uma semente num
tamanho não se correlaciona com a do outro: as correlações ficam entre −0,06 e +0,04, dentro do ruído de
±0,05. Mas as listas de índices sorteados se parecem mais que o acaso: o mesmo índice é buraco nos dois
tamanhos em 40% dos casos, nos pares de 51 a 801, e em 61% para 101 e 111. O efeito vem do embaralhamento
do NumPy. Como um mesmo índice cai em posições diferentes em redes de lados diferentes, ele não aparece
na geometria. O teste direto da independência que a análise supõe é o dos desfechos.

## O que se mede

Parte 1, sem dados: as coincidências por índice e por posição e as correlações locais acima, nos pares
(51, 101), (101, 201), (201, 401) e (401, 801).

Parte 2, com os dados da varredura fina (`limiar_dinamico_v3_moore1_eps1e-05_n09/`): para cada b e cada
par de tamanhos vizinhos (51 e 101, 101 e 201, 201 e 401), nos valores de p comuns,
- phi, a correlação entre os desfechos da mesma semente nos dois tamanhos (alcançou = 1; ancorou e
  indecisa = 0), nas células em que P_alc fica entre 0,1 e 0,9 nos dois;
- r_T, a correlação entre os territórios finais da mesma semente nos dois tamanhos, em todas as células.

O nulo vem de 1000 permutações das sementes do tamanho maior, com a mesma permutação em todos os p de um
b. O z contra o nulo é relatado, mas não decide: com muitas células, uma correlação pequena demais para
pesar pode sair significativa.

## Regra de decisão

- **ACEITA** se a média geral e a de cada um dos três pares ficam em |phi| ≤ 0,05 e |r_T| ≤ 0,05.
  Uma correlação dessa ordem entre a medida e a previsão mudaria a meia largura combinada da Eq. 3.6 em
  menos de 3%. O texto passa a dizer que os desfechos de uma mesma semente em tamanhos vizinhos não se
  correlacionam, citando o programa.
- **NÃO ACEITA** se alguma média passa de 0,05. O texto não afirma a independência antes de as bandas
  serem refeitas com reamostragem conjunta das sementes entre tamanhos e comparadas com as publicadas;
  se alguma barra mudar, a mudança entra como correção, com o seu efeito em cada número.

## Expectativa, escrita antes (não é regra)

ACEITA, com as médias de phi e de r_T abaixo de 0,02 em valor absoluto.
