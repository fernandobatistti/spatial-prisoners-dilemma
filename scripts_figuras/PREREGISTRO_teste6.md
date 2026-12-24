# Pré-registro do Teste 6: o destino das realizações indecisas, sem teto de passos

Escrito em 23/12/2026, à noite, antes de refazer com o método novo qualquer realização gravada com L ≥ 801. Programas:
`dinamica_local.py` (a dinâmica), `teste6.py` (roda) e `analise_teste6.py` (aplica estas regras), escritos com o Claude Opus 5.6 e
publicados no mesmo commit que este arquivo.

## 1. Por quê

- O motor só dá uma colônia por ancorada quando a rede inteira repete um estado. Uma colônia grande e parada tem centenas ou
  milhares de pedaços que oscilam, cada um com o seu período, e a rede só se repete depois do mínimo múltiplo comum de todos. Nos
  seis valores de b com sete tamanhos, chegaram ao teto sem decisão 6049 das realizações com L ≥ 801 e 837 das com L ≤ 401.
- A dissertação trata as indecisas como não alcance e dá ao lado a cota sem teto. Fora de b = 1,07, a cota p0 vale só para o teto, e o
  deslocamento em 7/5 fica sem decisão por causa de 26 colônias (Seções 5.1 e 6.2).
- `dinamica_local.py` faz a pergunta por partes: quando cada grupo de sítios que ainda muda volta a um estado seu, sem que outro
  sítio mude, a colônia está ancorada, e isso é uma prova, não uma aproximação. Não depende de teto.

## 2. O que já se sabe (o teste não é cego nestes pontos)

- As 117 600 realizações gravadas com L = 51, 101 e 201, refeitas pelo programa novo com o critério do motor, saem iguais em desfecho,
  território e instante; com os ciclos locais, nenhum desfecho contrário. As 2400 de b = 1,07 em L = 3201 já tinham sido refeitas
  por outro programa (`verif_limiar_3201.py`), com o mesmo resultado.
- Das 282 com L ≤ 401 que `diagnostico_indecisos.py` seguiu até 20 000 passos, 277 ancoram, 3 alcançam (as mesmas de antes) e 2 seguem indecisas em
  100 000, ambas em b = 1,633.
- Nos dados gravados de L = 3201, b de 1,07 a 1,55, nenhuma realização alcança a borda depois do passo 9770, com teto de 24 000. Em
  b = 1,633, ainda há alcances perto do teto, o último no passo 23 333.
- No Teste 5, das 478 indecisas de b = 1,633 em L = 1601 seguidas até 48 000 passos, 2 alcançaram e 65 repetiram um estado.
- Pilotos com sementes fora das 400 (1000 ou mais), com teto de 100 000 passos (`resultados_verificacao/piloto_teste6.jsonl`).
  L = 3201, b de 1,29 a 1,55, dois p perto do limiar em cada um, 160 realizações: 134 ancoram, 26 alcançam, nenhuma fica indecisa, e a
  última decisão sai no passo 10 945. L = 3201, b = 1,633, 12 realizações por ponto: em p = 0,1525, 11 ancoram e 1 fica indecisa; em
  0,15, 7 e 5; em 0,1475, 3 ancoram, 4 alcançam e 5 ficam indecisas. L = 1601, b = 1,633, p de 0,1475 a 0,16: de 48, 37 ancoram, 6
  alcançam e 5 ficam indecisas.

## 3. O que se roda

As sementes são as 400 de sempre (s = 0 a 399, semente 2000 + s), com a mesma colônia inicial. Teto de 100 000 passos.

| parte | o que | realizações |
|---|---|---|
| A | todas as que o motor deixou indecisas, nos seis b, em todos os L | 6886: 837 com L ≤ 401, 958 em 801, 2781 em 1601 e 2310 em 3201 |
| B | todas as outras de L = 3201 | 11 290 |

A Parte B não decide nada: confere, realização a realização, os dados de que saem as estimativas, e grava o alcance máximo de cada
uma, que o motor não gravou.

## 4. O que espero (escrito antes; serve para ver depois se eu errei)

1. Parte B: nenhuma diferença.
2. b = 1,29, 1,367, 1,45 e 1,55, L ≥ 801 (3397 realizações): todas decididas, e no máximo 3 alcançam. A cota sem teto desce até a
   cota com teto: 0,36, 0,22, 0,22 e 0,14.
3. b = 1,633, L = 3201: das 257 indecisas em p0 = 0,1525, no máximo 3 alcançam, e de 10 a 70 seguem indecisas; em 0,1475, no
   máximo 20 das 210 alcançam, e mais da metade segue indecisa. A cota para qualquer teto continua em aberto nesse b, e a meia altura
   sobe menos de 0,0003.
4. 8/5: os intervalos sem ajuste se separam para qualquer teto, com folga de 0,0059.
5. 7/5: as 26 indecisas de b = 1,367 em L = 801 ancoram, e a contagem fica em 53 contra 25 (valor-p de 0,002).

## 5. Regras de decisão

**Regra 1, a conferência.** Uma realização da Parte B confere se tem o mesmo desfecho e, quando alcança a borda, o mesmo território e
o mesmo instante. Se uma só não conferir, nada do Teste 6 entra no texto antes de a diferença ser explicada.

**Regra 2, a cota.** Em cada b, a cota para qualquer teto passa a ser o menor p a partir do qual nenhuma realização alcança a borda nem
segue indecisa, com os desfechos novos, no tamanho em que ele for menor.
- Se ela for igual a p0, o texto passa a dizer que p0 vale para qualquer teto, como já diz em b = 1,07.
- Se alguma realização alcançar em p ≥ p0, p0 fica como cota para o teto de 24 000 passos, e a nova entra ao lado.
- Se k realizações seguirem indecisas em p0, o texto diz quantas são e dá o limite com elas contadas como alcance, k/400.

**Regra 3, 8/5.** Os intervalos sem ajuste separam o deslocamento para qualquer teto se a cota para qualquer teto de b = 1,55 ficar
abaixo do cruzamento de b = 1,633. Os outros degraus são refeitos do mesmo modo e relatados como saírem.

**Regra 4, 7/5.** A do Teste 2 (`PREREGISTRO_testes.md`), na mesma célula: L = 801, p = 0,22, as 400 sementes dos dois lados, McNemar
exato bilateral. O deslocamento está confirmado se passam a invadir mais do que deixam, com valor-p menor que 0,05, também no pior
caso das que ainda seguirem indecisas. Nenhuma outra célula decide. Não é um teste novo: são as mesmas realizações, e o que muda é
saber o destino das 26. O veredito do Teste 2, não confirmado, fica no registro, e o texto diz que o novo veio depois, sem teto.

**Regra 5, as estimativas.** A meia altura, o cruzamento, a extrapolação e a estimativa de ponto continuam com os tetos publicados, e não
são trocadas. O texto diz quanto a meia altura muda com os desfechos sem teto; se, em algum b e L, ela mudar mais que a metade da
sua banda de 68%, os dois valores aparecem.

**O teto não aumenta depois de ver o resultado.** Quem seguir indeciso em 100 000 passos fica indeciso.

**O alcance máximo (Parte B) é exploratório.** Ele não decide nada aqui. Só entra no texto por decisão do Fernando, dito como exploratório.

## 6. O que entra no texto, qualquer que seja o resultado

As colunas das indecisas e da cota sem teto (Tabela 5.1 e a do artigo), as frases que hoje deixam a cota presa ao teto, o parágrafo de
7/5, as Seções 6.2 e 6.3, a conferência da Tabela 3.2 e o registro do Apêndice F. Primeiro a dissertação, depois o artigo. As previsões
erradas são ditas como erradas.

## 7. Custo

Estimado nos pilotos: cerca de 100 h de processador, isto é, de 7 a 14 h com 15 processos. Até 1 GB de memória por processo. Pode ser
interrompido e retomado, e pode ser dividido entre máquinas (`--fatia`).

## 8. Adendo de 24/12/2026, 00h30 (antes de qualquer resultado)

- A primeira tentativa, no notebook com 15 processos, parou por falta de memória logo no começo, pouco depois das 23h51 de 23/12.
  Nenhuma realização foi gravada (o `resultados.jsonl` ficou vazio), e nenhum desfecho apareceu.
- `teste6.py` mudou só no modo de distribuir o trabalho. Se faltar memória, ou se um processo morrer, ele recomeça as realizações em
  andamento com um processo a menos; um erro numa realização não derruba a rodada; em qualquer saída, os processos são encerrados; e o
  andamento traz uma previsão do fim. `dinamica_local.py` e `analise_teste6.py` são os mesmos, e as partes, o teto, as previsões e as
  regras não mudam.
- O teste passa a rodar no computador da faculdade (Ryzen 9 9950X, 64 GB), depois de `python teste6.py --teste` conferir ali.
- O custo da seção 7 estava subestimado. Em L = 3201 e p de 0,14 a 0,145, uma realização de b = 1,633 que alcança levou de 145 a 258 s
  (sementes 1000 e 1001), e não os 110 s que supus. A conta sobe para cerca de 130 h de processador, das quais 50 h na Parte A.
