# Pré-registro do Teste 5 (10/12/2026, noite, antes de qualquer dado novo)

Escrito e entregue antes de o Fernando rodar qualquer parte. Os programas são `teste5.py` (simula) e
`analise_teste5.py` (aplica estas regras). As previsões numéricas de p_1/2(3201) são calculadas por
`python analise_teste5.py --previsoes` só com os dados de antes (Tabela 5.1, L = 801 da Seção 5.1.7,
Teste 1 e Teste 4) e guardadas com data e hora em `resultados_verificacao/previsoes_teste5.json`, antes
da primeira realização do Teste 5.

## 1. Por quê

- O Fernando escolheu a opção B: o resultado principal do limiar passa a ser o **intervalo sem ajuste**
  entre o cruzamento do território dos dois maiores tamanhos (estimativa inferior, empírica) e a **cota
  p0**, o primeiro p a partir do qual nenhuma das 400 colônias alcança a borda (`cota_suporte.py`); a
  estimativa de ponto pré-registrada (ponto médio ± barra) fica como refinamento.
- O diagnóstico das indecisas (`indecisos_degraus.txt`) mostrou que 91% delas estão paradas; o
  mecanismo do teto quase não explica a inversão. Sobram o estrutural (a meia altura tende a um valor
  abaixo do limiar) e a grade (interpolação dentro de uma casa).
- O Teste 5 aperta a cota, separa as causas da inversão e acrescenta um sétimo tamanho.

## 2. As partes (400 sementes por ponto, s = 0 a 399, semente 2000 + s; colônia 9 × 9; mesmos testes de parada)

| parte | o que | pontos | teto |
|---|---|---|---|
| A | cauda de P_alc em L = 1601 | b = 1,07: 0,3675; 1,29: 0,365, 0,370, 0,375, 0,380; 1,367 e 1,45: 0,2225, 0,225, 0,2275; 1,55: 0,1425, 0,145, 0,1475; 1,633: 0,1525, 0,155, 0,1575 | 12 000 |
| B | grade de passo 0,0025 nas casas invertidas | b = 1,55: 0,1325, 0,135, 0,1375; b = 1,633: 0,1425, 0,145, 0,1475; em L = 401, 801 e 1601 | 20 000 (401, 801); 12 000 (1601) |
| C | destino das indecisas | as realizações de b = 1,633, L = 1601 indecisas em t = 12 000 no Teste 4 (478) | 48 000 |
| D | sétimo tamanho, L = 3201 | os seis b; grade pela regra da seção 4 | 24 000 |

Marcos em t = 3000, 6000, 12 000 e 24 000 (os menores que o teto). As estimativas usam tetos
proporcionais a L (3000 até 401; 6000 em 801; 12 000 em 1601; 24 000 em 3201), indecisas como não
alcance, como nas Tabelas 5.1, 5.7 e 5.10. A cota usa o estado final de cada realização.

## 3. Expectativas escritas antes (não são regras; servem para ver depois se eu errei)

- A: p0 desce pelo menos uma casa da grade fina em três ou mais dos seis b; em 1,29, p0(1601) fica em
  0,365 ou 0,370. A chance de os intervalos sem ajuste separarem o deslocamento em 8/5 é de cerca de 1/2.
- B: sem expectativa forte; os dois desfechos são informativos.
- C: poucas alcançam (menos de 5% das 478); com o teto longo, a inversão de 1,633 persiste.
- D: a previsão de p_1/2(3201) se confirma em 1,07; nos outros b, sem expectativa forte (em L = 1601 a
  extrapolação errou em 1,29, 1,367 e 1,45); o cruzamento (1601, 3201) fica acima do (801, 1601);
  p0(3201) ≤ p0(1601); o colchete de sete tamanhos vale em 1,07, 1,29, 1,367 e 1,45.

## 4. Regras de decisão

**Cota (todas as partes).** p0(L) = o menor p da grade de L a partir do qual nenhuma realização alcança
(convenção da Tabela 5.1, indecisas = travadas) ou nenhuma alcança nem segue indecisa (sem teto), nele e
em todos os p acima. A cota de cada b é o menor p0 entre os tamanhos. Com 0 de n, P_alc ≤ 1 − 0,05^(1/n)
com 95%. Relatada como sair.

**8/5 (pergunta secundária).** Os intervalos sem ajuste separam o deslocamento em 8/5 se p0(1,55) <
cruzamento(1,633) ou p0(1,633) < cruzamento(1,55), com os cruzamentos do maior par de tamanhos.

**5B.** Seis tamanhos com a grade fina em 801 e 1601 (em L = 401 os pontos novos entram só no cruzamento
(401, 801), como no Teste 4). Inversão = cruzamento − extrapolação. PERSISTE se maior que a parte
estatística da barra; DESAPARECE se ≤ 0 (o colchete vale); INDETERMINADA entre os dois. Leitura: persiste
→ a grade não explica a inversão; desaparece → a grade a explicava.

**5C.** Os desfechos com teto de 48 000 nas 478 realizações, só na grade do Teste 4 em L = 1601 (para
mudar só o teto); seis tamanhos; mesma regra da inversão. Leitura: persiste → o teto não explica a
inversão em 1,633; desaparece → explicava.

**Conclusão conjunta.** Se 5B e 5C dão PERSISTE em 1,633, o texto atribui a inversão ao mecanismo
estrutural, como a explicação que sobra; se uma delas dá DESAPARECE, ao mecanismo correspondente; com
INDETERMINADA, as causas seguem não separadas, e o texto diz isso.

**Grade da Parte D.** Para cada b, os p da grade de L = 1601 (Testes 1, 4 e 5) de cruzamento(801, 1601) −
0,01 até p0(1601), inclusive (se 1601 não tiver p0, até o maior p da sua grade); no mínimo 5 pontos,
completando para baixo. Fixada por `analise_teste5.py` quando A e B estiverem completas, gravada com data e
hora em `grade_3201_teste5.json`.

**5D-1.** p_1/2(3201) medido contra a previsão guardada: confirmada se |z| ≤ 2 (z com as meias larguras
de 68% combinadas, como no Teste 4).

**5D-2.** Colchete de sete tamanhos: cruzamento (1601, 3201) contra a extrapolação com L = 51 a 3201.

**5D-3.** p*_c de sete tamanhos: MANTIDO se dentro do intervalo de seis tamanhos; REVISTO se fora. Em
qualquer caso, passa a ser a estimativa de ponto desse b.

**5D-4.** Novo intervalo sem ajuste: de cruzamento(1601, 3201) até a cota.

**Interrupção.** Se a Parte D for parada antes de 400 sementes, as decisões usam as sementes completas em
todos os pontos de 3201 daquele b, desde que sejam pelo menos 200; abaixo disso, D fica sem decisão para
aquele b, e o texto usa os seis tamanhos.

## 5. O que entra no texto

O que sair, como sair: na opção B, os intervalos sem ajuste finais (com 3201 onde houver), a cota com as
duas convenções, o veredito de 5B e 5C sobre as causas da inversão, e a estimativa de ponto de seis ou sete
tamanhos. Primeiro na dissertação (com os dois programas citados), depois no artigo.

## 6. Custos estimados (piloto de 10/12 nesta máquina, um processo; na dele, multiplicar por 2 a 5)

- L = 3201: uma realização que trava cedo, 1 a 3 s; uma que alcança, ~76 s (b = 1,07, p = 0,360); uma
  indecisa até 24 000 passos, de 4 a 270 s (b = 1,633, p = 0,15). Memória: ~0,66 GB por processo.
- A + B + C: 15 a 30 h com 15 processos. D: 1 a 4 dias com 15 processos (10 processos se a memória for
  de 16 GB ou menos).

## 7. Adendo de 12/12/2026, 20:15 (escrito antes de qualquer resultado da Parte D)

- Decisão do Fernando: a Parte D roda até 400 sementes em todos os 34 pontos de L = 3201, por mais que
  demore. A regra de interrupção da seção 4 deixa de valer, e as decisões 5D-1 a 5D-4 usam as 400 sementes.
- A decisão usou apenas o ritmo das realizações. `previsao_parte_d.py` lê só os tempos e a grade, nunca os
  desfechos; às 20h de 12/12, com 486 das 13 600 realizações feitas, ele projetava o fim das 400 sementes
  para perto de 18/12/2026, com 15 processos.
- Nenhum desfecho de L = 3201 apareceu nas saídas enviadas até este adendo: `tabelas_limiar.py` só conta as
  sementes por ponto dos tamanhos incompletos. Até os 34 pontos terem as 400 sementes, não se rodam
  `analise_teste5.py` nem `teste5.py --resumo`; `previsao_parte_d.py` e `tabelas_limiar.py` podem ser
  rodados, porque só mostram tempos e contagens de L = 3201.
- Se a rodada passar para outro computador, a pasta de dados vai junto e `teste5.py` continua das sementes
  que faltam. Antes de continuar lá, `python teste5.py --teste` refaz realizações já gravadas e as compara,
  semente a semente; a rodada só continua se todas forem iguais.

## 8. Adendo de 17/12/2026 (escrito antes de qualquer resultado da Parte D)

- O Fernando ganhou acesso a um segundo computador (Ryzen 9 9950X). A Parte D passa a rodar nas duas
  máquinas: a principal continua `teste5.py --partes D`, que sobe a partir da semente 0; a segunda roda
  `teste5_maquina2.py`, que chama as mesmas funções, nos mesmos 34 pontos e com o mesmo teto, descendo a
  partir da semente 399 e gravando numa pasta própria.
- Nada no desenho muda: as mesmas 400 sementes por ponto, as mesmas regras 5D-1 a 5D-4.
- Antes de rodar, a segunda máquina passa por `python teste5.py --teste` (refaz realizações do Teste 4 e as
  compara, semente a semente); a rodada só começa se todas forem iguais.
- `juntar_teste5.py --juntar` só junta se todas as realizações feitas nas duas máquinas forem idênticas
  campo a campo; senão, para sem juntar nada. Nem ele nem `juntar_teste5.py --estado` leem desfechos: só
  contam realizações e comparam registros.
