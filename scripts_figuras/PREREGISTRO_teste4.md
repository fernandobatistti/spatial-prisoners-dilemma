# Pré-registro do Teste 4 — os degraus depois de 4/3 e de 3/2 com L = 801 e 1601

**Data:** 08/12/2026, antes de qualquer realização do Teste 4 no computador do autor.
**Scripts:** `testes_degraus.py` (simula), `analise_testes_degraus.py` (aplica as regras abaixo),
`rodada_janela.py` (núcleo, sem mudança), todos em `scripts_figuras/`.

**O que já foi visto:**

- Dos pontos do teste (sementes 2000 a 2399 nas grades abaixo), nenhuma realização.
- Aqui no chat, só tempos de execução, com sementes **fora** do teste (3000 a 3005): em L = 801, perto
  dos limiares dos quatro valores de b, e em L = 1601. Os desfechos não foram anotados nem usados. As
  grades da Parte A foram escritas antes dessas medidas.
- Já conhecidos e publicados (dissertação, Seção 5.1.5; `testes_estresse.txt`): os dados do Teste 2
  em L = 801, b = 1,367 e 1,45, p = 0,20; 0,22; 0,24, teto de 20 000 passos. Alcançam 358, 44 e 0 das
  400 realizações em b = 1,367 e 374, 72 e 0 em b = 1,45; as indecisas são 2, 26 e 2 e 4, 121 e 19.
  Com teto de 3000, as contagens de alcance são as mesmas. Por isso **a regra 4A não é cega em
  b = 1,367 e 1,45**: a previsão sai só dos dados de L ≤ 401, mas parte do valor medido em L = 801 já
  é conhecida. Em b = 1,55 e 1,633 não existe nenhum dado de L > 401.

Este teste existe porque o autor perguntou se os testes novos cobriam os três limiares que movem p\*_c
(4/3, 3/2 e 5/3; Seção 5.1.5). Não cobriam: L = 801 e 1601 só foram simulados no patamar antes de 4/3
(b = 1,07 e 1,29); o Teste 2 em L = 801 foi só o teste pareado de 7/5, que não mede p\*_c.

---

## Afirmações sob teste

Tabela 5.1 da dissertação (Tabela IV do artigo), quatro tamanhos (L = 51 a 401), teto de 3000 passos:

| b | intervalo k/m | inferior: cruzamento (201, 401) | superior: extrapolação | p\*_c | intervalo publicado | ψ |
|---|---|---|---|---|---|---|
| 1,367 | 4/3–7/5 | 0,195 | 0,211 | 0,203 ± 0,010 | [0,193; 0,213] | 1,37 |
| 1,45 | 7/5–3/2 | 0,200 | 0,215 | 0,208 ± 0,011 | [0,197; 0,219] | 1,52 |
| 1,55 | 3/2–8/5 | 0,127 | 0,135 | 0,131 ± 0,006 | [0,125; 0,137] | 1,08 |
| 1,633 | 8/5–5/3 | 0,136 | 0,145 | 0,140 ± 0,006 | [0,134; 0,146] | 1,13 |
| 1,70 | 5/3–7/4 | sem invasão em p = 0; 0,1; 0,2 | | | | |

e, no resumo do artigo: p\*_c "about 0.20 up to 3/2, and about 0.13 to 0.14 up to 5/3; above 5/3 the
colony does not invade even the lattice without holes". Mais duas afirmações que o teste pode mudar:
a hipótese H2 (os degraus estão em 4/3, 3/2 e 5/3) e a ressalva da Seção 5.1.6, de que, para b > 7/5,
a dependência do limiar com o horizonte de tempo em redes grandes "não foi resolvida".

## Desenho

Protocolo idêntico ao da Tabela 5.1: colônia 9 × 9, imitar o melhor, síncrono, ε = 10⁻⁵, vizinhança de
Moore sem autointeração, critério de alcance a distância ≥ L//2 − 1, as mesmas sementes 2000 a 2399
(aninhadas em p e idênticas entre os valores de b), 400 realizações por ponto. Cada realização é
calculada na janela de `rodada_janela.py`, já conferida contra a rede inteira, e anota o estado em
t = 3000, 6000 e 12 000 ("marcos"): o desfecho e o território que a rodada teria com esses tetos.

- **Parte A.** L = 801 com teto de 20 000 passos, passo 0,01 em p: b = 1,367 e 1,45 de 0,17 a 0,25;
  b = 1,55 de 0,08 a 0,18; b = 1,633 de 0,09 a 0,19. L = 401 nos p ímpares dessas grades (os pares já
  existem, na grade da Tabela 5.1), para o cruzamento entre 401 e 801. Controle acima de 5/3: b = 1,70
  em L = 801, p = 0; 0,1; 0,2.
- **Parte B.** L = 1601 com teto de 12 000 passos (o da Tabela 5.8), passo 0,01. A grade sai da
  Parte A por esta regra, aplicada pelo script: de 0,01 abaixo do cruzamento (401, 801) a 0,01 acima
  de p_1/2(801), em múltiplos de 0,01 (arredondando para fora), com no mínimo 5 pontos (completando
  alternadamente acima e abaixo), dentro da grade de 801. A grade e as previsões para L = 1601 ficam
  gravadas, com data e hora, antes de existir qualquer dado de L = 1601; o script da Parte B se recusa
  a rodar sem elas.

## Procedimento (o mesmo das Tabelas 5.1, 5.7 e 5.8)

Tetos proporcionais a L: 3000 passos até L = 401, 6000 em L = 801, 12 000 em L = 1601; indecisos
contados como não alcance. Meias alturas: até L = 401, na grade de passo 0,02 da Tabela 5.1; em 801 e
1601, na grade de passo 0,01. Estimativa inferior: o cruzamento do território entre os dois maiores
tamanhos, na grade comum de passo 0,01. Estimativa superior: a extrapolação p_1/2(L) = p\*_c + aL^(−ψ),
com ψ livre (varredura de 0,20 a 3,00). p\*_c = ponto médio; barra = metade da distância + a maior
meia largura das bandas de 68 %. Bootstrap: 1000 reamostragens das sementes, o mesmo conjunto de
índices em todos os p de um tamanho, tamanhos independentes. Os estimadores são os de
`fig_5_01_03_limiar_dinamico.py`, importados sem mudança.

Antes de tudo, o script confere que reproduz a Tabela 5.1 a partir dos dados gravados (cruzamento,
extrapolação e ψ iguais aos de `analise_resumo.json`; valores arredondados iguais aos da tabela) e que
as 2400 realizações de L = 801 repetidas do Teste 2 saem idênticas. Se uma dessas conferências falhar,
nenhuma regra vale até a causa ser achada.

## Regras de decisão (aplicadas por `analise_testes_degraus.py`, sem ajuste depois de ver os dados)

Para cada b = 1,367; 1,45; 1,55; 1,633:

- **4A — previsão fora da amostra em L = 801.** O ajuste de quatro tamanhos (o da Tabela 5.1) prevê
  p_1/2(801); mede-se p_1/2(801) com teto de 6000. z = (medido − previsto) / meia largura combinada
  (as duas bandas de 68 % somadas em quadratura). **Confirmada** se |z| ≤ 2. Em b = 1,367 e 1,45 o
  resultado é relatado com a ressalva de que não é cego (acima).
- **4B — colchete com cinco tamanhos.** Inferior = cruzamento (401, 801); superior = extrapolação com
  L = 51 a 801. **Mantido** se inferior ≤ superior; **invertido** caso contrário.
- **4C — o número publicado.** Com o p\*_c de cinco tamanhos (e, se a Parte B rodar, com o de seis,
  que então decide): **refutado para cima** se o cruzamento sozinho passa do limite superior do
  intervalo publicado; **refutado para baixo** se a extrapolação sozinha fica abaixo do limite
  inferior; **mantido** se o colchete vale e o ponto médio cai no intervalo publicado; **a revisar**
  nos outros casos.
- **4D — horizonte de tempo em L = 801.** Refaz-se o p\*_c de cinco tamanhos com o teto de L = 801 em
  20 000 (os menores continuam com 3000). O horizonte **não pesa** se |p\*_c(20 000) − p\*_c(6000)| ≤ a
  barra de cinco tamanhos; **pesa** caso contrário. Relatam-se também os tetos de 3000 e 12 000, as
  indecisas e os alcances depois de t = 3000 e de 6000.
- **4E — previsão fora da amostra em L = 1601 (Parte B).** O ajuste de cinco tamanhos prevê
  p_1/2(1601), medido com teto de 12 000. **Confirmada** se |z| ≤ 2.
- **4F — colchete com seis tamanhos (Parte B).** Inferior = cruzamento (801, 1601); superior =
  extrapolação com L = 51 a 1601. **Mantido** se inferior ≤ superior.

E, com as estimativas finais (seis tamanhos se houver, senão cinco):

- **4G — os degraus (H2).** Em 4/3: p\*_c(1,29) com seis tamanhos, 0,3521 ± 0,0011 (Tabela 5.8),
  contra p\*_c(1,367); em 3/2: p\*_c(1,45) contra p\*_c(1,55). O degrau está **resolvido** se a
  diferença passa da soma das barras, no sentido publicado.
- **4H — acima de 5/3.** Em b = 1,70, L = 801, p = 0; 0,1; 0,2: **confirmado** se nenhuma das 1200
  realizações alcança a borda.

Só descritivos, sem veredito: as diferenças em 7/5 (1,367 contra 1,45) e em 8/5 (1,55 contra 1,633)
diante da soma das barras; o p\*_c com os indecisos contados como alcance; o teste sem ajuste (os quatro
critérios de `teste_sem_ajuste.py`, as duas convenções) com os pares (401, 801) e (801, 1601).

Uma rodada incompleta não decide nada: o script marca todos os vereditos como provisórios.

## O que cada desfecho faz com a dissertação e o artigo

Tudo entra primeiro na dissertação (nova subseção na Seção 5.1 e nova tabela), depois no artigo, com
os números como saírem.

| desfecho | consequência |
|---|---|
| todas as regras passam | Os três degraus passam a ter os dois lados com cinco (ou seis) tamanhos. A Tabela IV do artigo ganha as colunas de mais tamanhos para b = 1,367 a 1,633, como a Tabela VI fez para 1,07 e 1,29; o resumo passa de "about 0.20" e "about 0.13 to 0.14" aos valores com barra. A ressalva do horizonte (Seção 5.1.6) é substituída pelo resultado de 4D. |
| 4C a revisar | O p\*_c daquele b passa ao valor de cinco (ou seis) tamanhos, como aconteceu em b = 1,29. |
| 4C refutado | O valor da Tabela 5.1 sai do resumo e do texto para aquele b; entra o novo, com a frase de que quatro tamanhos não bastavam nesse degrau. |
| 4B ou 4F invertido | Naquele b, o artigo dá as duas estimativas no maior tamanho e um intervalo que as contenha, e diz que o colchete deixou de valer. |
| 4A ou 4E falha | Como em b = 1,29: a extrapolação de expoente livre não prevê bem o tamanho seguinte naquele b, e é tratada só como estimativa superior empírica. |
| 4D pesa | O limiar daquele b passa a ser dado com os dois tetos, e a ressalva do horizonte fica, agora com a medida. |
| 4G não resolvido | A afirmação de que aquele degrau move p\*_c passa a depender do tamanho; H2 é reescrita. |
| 4H refutado | "Above 5/3 the colony does not invade" sai do resumo e da Tabela IV. |

## O que nenhum desfecho muda

A distância entre os dois limiares: em L = 801, b = 1,367 e 1,45, p = 0,24, nenhuma das 400
realizações alcança a borda, nos dois valores de b (Teste 2), contra p_c = 0,5927. Os testes podem
mover p\*_c dentro de cada patamar; não podem aproximá-lo da percolação.

## Expectativa, escrita antes

- **b = 1,367 e 1,45:** o Teste 2 já mostra P_alc(801) caindo de perto de 0,9 em p = 0,20 para 0,11 e
  0,18 em 0,22, de modo que p_1/2(801) fica entre 0,20 e 0,22, como o ajuste de quatro tamanhos
  sugere (superior 0,211 e 0,215). Espero 4A, 4B e 4C passarem e a barra encolher.
- **b = 1,55 e 1,633:** é onde tenho menos confiança. O teste sem ajuste com L = 201 e 401 (Tabela A.8)
  vê P_alc cair devagar com L logo abaixo do limiar; se isso continuar em 801, p_1/2(801) pode ficar
  abaixo do previsto (4A falha) e o limiar pode descer (4C a revisar, para baixo).
- **Horizonte (4D):** nas células do Teste 2 nenhuma realização alcançou depois de t = 3000; espero que
  o horizonte não pese em L = 801. Em L = 1601 tenho menos certeza: em b = 1,29, 19 realizações de
  L = 1601 só se decidiram depois de t = 6000 (8 em p = 0,355 e 11 em 0,360; `testes_estresse.txt`).
- **4G e 4H:** espero que passem; na Tabela 5.1, os degraus em 4/3 e 3/2 são várias vezes maiores que
  a soma das barras dos dois lados.

## Custo estimado (15 processos)

Parte A: cerca de 25 600 realizações, a maioria de poucos segundos; as que ficam indecisas até
t = 20 000 em L = 801 levam perto de um minuto. Estimativa: 1 a 3 h. Parte B: cerca de 8000 a 10 000
realizações em L = 1601, de 10 s a pouco mais de 1 min cada. Estimativa: 4 a 10 h. O script mostra o
tempo restante enquanto roda.

## Se algo der errado

Se um erro de programa aparecer depois de ver os dados, a correção é mostrada em diff, a rodada
afetada é refeita, e o relato diz o que mudou e por quê. As regras acima não mudam.
