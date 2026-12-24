# Limiar dinâmico de invasão da cooperação no Dilema do Prisioneiro espacial em redes diluídas

Código, dados e texto da dissertação de mestrado de **Fernando José Zardinello Batistti**,
Programa de Pós-Graduação em Física Aplicada (PPGFISA) da Universidade Federal da Integração
Latino-Americana (UNILA), sob orientação do **Prof. Dr. Luciano Calheiros Lapas**.

O trabalho mede até que fração de buracos uma colônia de cooperadores consegue invadir um mar de
desertores, no Dilema do Prisioneiro espacial com vizinhança de Moore, atualização síncrona e
imitação do melhor vizinho, e compara esse limiar dinâmico com o limiar geométrico de percolação.
O PDF da dissertação está em `Dissertacao.pdf`.

A versão correspondente a este texto é a etiqueta **v1.4**.

## Estrutura

| pasta ou arquivo | conteúdo |
|---|---|
| `Dissertacao.tex`, `head.tex`, `pacotes.tex`, `definicoes.tex`, `dados.tex` | o documento LaTeX (abnTeX2) |
| `capitulos/`, `apendices/`, `pretextuais/` | o texto |
| `figuras/` | as figuras, todas geradas pelos scripts |
| `referencias.bib` | as referências |
| `scripts_figuras/` | o motor (`engine_v2.py`), os executores dos experimentos, os scripts das figuras e tabelas e as pastas de dados |
| `scripts_figuras/LEIA-ME.md` | **o guia de reprodução:** qual script gera cada figura, tabela e número do texto, de quais dados, e quanto tempo leva |
| `scripts_figuras/PREREGISTRO_*.md` | as previsões e as regras de decisão escritas antes de cada teste (Apêndice F) |

## Reproduzir

```bash
pip install -r requirements.txt
cd scripts_figuras
python gerar_figuras.py        # refaz todas as figuras a partir dos dados gravados
```

Os executores dos experimentos são retomáveis e, quase todos, paralelos, com uma conferência rápida contra os
dados gravados (`--conferir`). Os executores, os tempos e as pastas de dados estão no
`scripts_figuras/LEIA-ME.md` e no Apêndice E da dissertação.

Para compilar o texto: `latexmk -pdf Dissertacao.tex`.

## Dados

As pastas de dados ficam dentro de `scripts_figuras/` (cerca de 340 MB no total) e guardam o
resultado de cada realização, e não médias. Por isso os testes pareados podem ser refeitos sem
simular de novo. A semente de cada realização é a mesma em todos os experimentos do Capítulo 5.

## Licença

MIT para o código (`LICENSE`) e CC BY 4.0 para o texto e os dados (`LICENSE-TEXTO-E-DADOS.md`).
