"""
Figura 3.3 — Os pontos simulados do limiar dinâmico (limiar_grades.pdf).

Os valores de p simulados em cada b e em cada tamanho L, nos seis valores de b que chegam a L >= 801.
As grades são as de tabelas_limiar.grades_dos_parametros(); `python tabelas_limiar.py --conferir` confere
que elas são as dos arquivos de dados e imprime a lista exata dos valores, que não está no texto.
Preto: L <= 401; azul: L >= 801. Os outros cinco valores de b (1,155, 1,183, 1,225, 1,24 e 1,70) estão
na legenda.

Imprime o número de pontos de cada b e L. Não lê dados nem simula.

    python fig_3_grades_limiar.py
"""
import estilo as E
import tabelas_limiar as TL

E.aplicar()

BS = (1.07, 1.29, 1.367, 1.45, 1.55, 1.633)
LS = (51, 101, 201, 401, 801, 1601, 3201)


def main():
    G = TL.grades_dos_parametros()
    print('  pontos de p por b e L:')
    for b in BS:
        print(f'    b = {b}: ' + ', '.join(f'{L}: {len(G[b].get(L, []))}' for L in LS))
    print(f'  L = 3201: {sum(len(G[b].get(3201, [])) for b in BS)} pontos')
    fig, axs = E.figura(3, 2, altura=10.0, largura=1.0)
    for ax, b in zip(axs.ravel(), BS):
        for k, L in enumerate(LS):
            ps = G[b].get(L, [])
            ax.plot(ps, [k] * len(ps), 'o', ms=2.6, mec='none', color=E.PRETO if L <= 401 else E.AZUL)
        todos = sorted({p for L in LS for p in G[b].get(L, [])})
        ax.set_xlim(todos[0] - 0.01, todos[-1] + 0.01)
        ax.set_ylim(-0.6, len(LS) - 0.4)
        ax.set_yticks(range(len(LS)))
        ax.set_yticklabels([f'${L}$' for L in LS])
        ax.grid(axis='x', color=E.CINZA_CLARO, linewidth=0.4)
        ax.set_title(r'$b=%s$' % E.num(b), pad=2)
        E.virgula(ax, eixos='x')
    for ax in axs[-1]:
        ax.set_xlabel(r'$p$')
    for ax in axs[:, 0]:
        ax.set_ylabel(r'$L$')
    E.salvar(fig, 'limiar_grades')


if __name__ == '__main__':
    main()
