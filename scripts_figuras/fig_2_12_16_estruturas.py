"""
Figuras 2.12 a 2.16 — estruturas coerentes (Seção 2.2.5): estrutura_desertor_unico.pdf,
estrutura_caleidoscopio.pdf, estrutura_invasao_cruz.pdf, estrutura_caminhante.pdf e
estrutura_big_bang.pdf.

Só chama engine_exemplos.py sem gravar os quadros. Para os quadros passo a passo, numa pasta
por estrutura, rode `python engine_exemplos.py`. Leva cerca de 30 s.
"""
import engine_exemplos

engine_exemplos.main(['desertor_unico', 'caleidoscopio', 'invasao_cruz', 'caminhante',
                      'big_bang', '--sem-quadros'])
