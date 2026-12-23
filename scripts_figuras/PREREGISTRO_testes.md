# Pré-registro dos testes de estresse do artigo 1

**Data:** 08/12/2026, antes de qualquer rodada dos testes no computador do autor.
**Scripts:** `testes_estresse.py` (simula), `analise_testes_estresse.py` (aplica as regras abaixo),
`rodada_janela.py` (núcleo), todos em `scripts_figuras/`.
**O que já foi visto dos dados novos:** só as realizações usadas para medir tempo, aqui no chat:
cinco em L = 1601 (b = 1,07: sementes 0 e 1 em p = 0,35, semente 1 em 0,36, semente 0 em 0,37;
b = 1,29: semente 0 em 0,35) e doze em L = 801, p = 0,22 (sementes 0 a 5 em b = 1,367 e 1,45).
Nenhuma estimativa foi calculada com elas.

O objetivo é tentar derrubar três afirmações do artigo com dados que ainda não existem, com a regra de
decisão escrita antes. Se uma regra falhar, o artigo muda; o resultado entra primeiro na dissertação.

---

## Teste 1 — sexto tamanho, L = 1601

**Afirmações sob teste** (`analise_L801.txt`; Tabela 5.7 da dissertação; Tabela VI e Sec. IV D do artigo):

| b | p*_c com cinco tamanhos | intervalo | inferior: cruzamento (401, 801) | superior: extrapolação 51–801 |
|---|---|---|---|---|
| 1,07 | 0,3582 ± 0,0038 | [0,3544; 0,3620] | 0,3553 | 0,3610 (a = 4,837; x = 1,120) |
| 1,29 | 0,3501 ± 0,0018 | [0,3483; 0,3519] | 0,3496 | 0,3506 (a = 2,845; x = 0,955) |

e a hipótese do método: a estimativa inferior sobe com L por baixo e a superior desce por cima, de modo
que as duas continuam em lados opostos de p*_c.

**Desenho.** Mesmo protocolo do experimento do limiar (colônia 9 × 9, imitar o melhor, síncrono,
ε = 10⁻⁵, sementes 2000 a 2399 aninhadas em p e idênticas entre b). L = 1601 com teto de 12 000 passos:
b = 1,07 em p = 0,350; 0,355; 0,360; 0,365; 0,370 e b = 1,29 em p = 0,340; 0,345; 0,350; 0,355; 0,360.
L = 801 nos p que faltam para a grade comum (teto 6000): 0,355 e 0,365 (b = 1,07); 0,345 e 0,355 (b = 1,29).

**Previsões (pontuais, do ajuste de cinco tamanhos publicado):**
p_1/2(1601) = **0,3622** em b = 1,07 e **0,3531** em b = 1,29. As bandas de 68 % saem do bootstrap
dos dados de L ≤ 801 (o script as calcula; não usam nenhum dado de L = 1601).

**Regras (aplicadas por `analise_testes_estresse.py`, sem ajuste depois de ver os dados):**

- **1A — previsão fora da amostra.** z = (medido − previsto) / meia largura combinada.
  Confirmada se |z| ≤ 2. (Em L = 801, o mesmo teste deu z = −1,1 e +0,5.)
- **1B — colchete.** Inferior nova = cruzamento do território entre 801 e 1601; superior nova =
  extrapolação com L = 51 a 1601. Colchete **mantido** se inferior ≤ superior; **invertido** caso contrário.
- **1C — o número do artigo.** p*_c de seis tamanhos = ponto médio, barra = metade da distância + maior
  meia largura (a definição da Tabela 5.1). **Mantido** se o colchete vale (1B) e o ponto médio cai no
  intervalo publicado; **refutado** se o cruzamento (801, 1601) sozinho passa do limite superior do
  intervalo publicado; **a revisar** nos outros casos.

**O que cada desfecho faz com o artigo:**

| desfecho | consequência |
|---|---|
| 1A, 1B e 1C passam | O artigo ganha um segundo teste fora da amostra e um sexto tamanho; P6 vira uma frase positiva ("a sixth size, simulated after the analysis was fixed, ..."); p*_c pode passar ao valor de seis tamanhos. |
| 1B inverte (o mais provável em b = 1,29, ver abaixo) | A barra de ± 0,002 em b = 1,29 sai; o artigo passa a dar as duas estimativas em L = 1601 e um intervalo que as contenha, e diz que o colchete deixou de valer na sexta duplicação. A conclusão central não muda. |
| 1C refutado | p*_c sobe; o resumo, a Tabela VI e a Discussão mudam de número. A conclusão central não muda. |
| 1A falha | A extrapolação com expoente livre não prevê bem: o texto passa a tratá-la só como estimativa superior empírica. |

**O que nenhum desfecho muda.** A distância a p_c: em L = 801 e p = 0,38, nenhuma das 400 realizações
alcança a borda, nos dois valores de b (`analise_L801.txt`). Como P_alc(L) ≥ P∞ (com teto suficiente),
P∞(0,38) é no máximo da ordem de 10⁻³, sem extrapolação nenhuma, contra p_c = 0,5927. Os testes podem
mover p*_c de alguns milésimos, não a conclusão de que a invasão para muito antes da percolação.

**Expectativa honesta, escrita antes:** em b = 1,07 espero que o colchete se mantenha (o cruzamento
deve ficar perto de 0,359, abaixo de 0,3610; o teste exploratório de espalhamento em L = 1001 e 2001,
Seção 5.3.4, põe a troca de comportamento entre 0,358 e 0,366). Em b = 1,29 o colchete tem só 0,001 de
largura e a inferior subiu 0,0056 na última duplicação: é bem possível que inverta.

## Teste 2 — o deslocamento em 7/5, confirmação em L = 801

**Afirmação sob teste** (Tabela IX; Sec. V A): o deslocamento de p*_c em 7/5 é "provável": em L = 401,
p = 0,22, 101 realizações passam a invadir e 63 deixam de invadir (McNemar p = 0,004; pior caso 0,039),
mas não resiste a Bonferroni sobre 29 células (0,11).

**Desenho.** b = 1,367 e 1,45, L = 801, p = 0,20; 0,22; 0,24, sementes 2000 a 2399 (as mesmas dos dois
lados), teto de 20 000 passos.

**Regra 2 (um único teste, sem correção de multiplicidade):** na célula fixada p = 0,22, teto 20 000,
indecisos contados como não alcance: **confirmado** se passam a invadir > deixam de invadir, McNemar
exato bilateral p < 0,05 e p < 0,05 também no pior caso dos indecisos. **Sentido oposto** se deixam >
passam com p < 0,05. **Não confirmado** nos outros casos. As células 0,20 e 0,24 e o teto de 3000 são
relatados sem inferência.

**Consequência:** confirmado → "probable" vira "confirmed by a pre-registered test at L = 801";
não confirmado → o artigo diz que o efeito de L = 401 não se confirmou em 801 e que o deslocamento em
7/5 fica em aberto; sentido oposto → a frase sobre 7/5 sai do resumo dos degraus.

## Teste 3 — incerteza dos expoentes da queima (já rodado aqui)

`queima_incerteza.py` refaz as 6000 redes da Fig. 2.30 com o mesmo gerador; as somas coincidiram,
posição por posição, com o cache da figura. Bootstrap sobre as redes (1000 reamostragens):
η = 0,565 ± 0,006 (teoria 0,585), δ = 0,084 ± 0,003 (0,092), expoente de R² = 1,747 ± 0,002 (1,769).
As diferenças para a teoria valem 3,3, 2,6 e 9,8 desvios: são sistemáticas (correções de escala em
t ≤ 200), não flutuação. Não há regra de decisão: o resultado só dá a barra que faltava (item D12).
