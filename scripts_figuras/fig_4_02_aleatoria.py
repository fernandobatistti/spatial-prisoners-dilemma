"""
Figura 4.2 — três sementes da validação com condição inicial aleatória, b = 1,65
(validacao_aleatoria.pdf): coexistência, extinção e caminhante.

Só chama engine_exemplos.py sem gravar os quadros (que ficam em
exemplos/aleatoria/ quando se roda `python engine_exemplos.py aleatoria`). Confere que as
três sementes reproduzem a fração estacionária de dados/resumo_validacao.csv. Leva ~10 s.
"""
import engine_exemplos

engine_exemplos.main(['aleatoria', '--sem-quadros'])
