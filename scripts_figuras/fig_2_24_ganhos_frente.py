"""
Figura 2.24 — Ganhos na fronteira entre cooperadores e desertores (ganhos_frente.pdf).

Rede de Moore, R = 1, S = P = 0, T = b, sem autointeração: o ganho de um cooperador é o
número k de vizinhos cooperadores, e o de um desertor é b vezes o número m de vizinhos
cooperadores. Cada célula mostra o seu ganho; as células com contorno grosso mudam de
estratégia no passo seguinte, para o valor de b indicado. Como em todo o trabalho, cada b fica
dentro de um intervalo aberto entre limiares k/m (1,45 entre 7/5 e 3/2; 1,55 entre 3/2 e 8/5;
1,8 entre 7/4 e 2): num limiar, o desempate dependeria da punição epsilon, que a figura não usa.
Os quatro casos são calculados com o núcleo do jogo (nucleo_numpy.passo_racional), e o script
confere as condições citadas no texto:
  (a) frente reta: o desertor da fronteira coopera se 5 > 3b; o cooperador deserta se 3b > 8;
  (b) buraco atrás da frente: com b = 1,45 o desertor à frente do buraco não coopera (4 < 3b);
  (c) buraco na linha da frente: com b = 1,8 (frente reta parada) o desertor à frente do
      buraco coopera (4 > 2b);
  (d) reentrância e saliência: o recuo é preenchido se 7 > 5b, a saliência recua se 4b > 6.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import estilo as E
from nucleo_numpy import passo_racional

E.aplicar()

L = 24                       # rede periódica; a janela desenhada fica longe da outra frente
JAN = (8, 16, 8, 16)         # linhas e colunas desenhadas
COR = {0: E.AZUL, 1: E.VERMELHO, 2: E.PRETO}


def base():
    g = np.ones((L, L), int)
    g[:, :12] = 0            # cooperadores nas colunas 0-11, desertores nas 12-23
    return g


def casos():
    g_a = base()
    g_b = base(); g_b[12, 10] = 2
    g_c = base(); g_c[12, 11] = 2
    g_d = base(); g_d[12, 11] = 1; g_d[9, 12] = 0
    return [(g_a, 1.45, r'(a) Frente reta, $b=1{,}45$'),
            (g_b, 1.45, r'(b) Buraco atrás da frente, $b=1{,}45$'),
            (g_c, 1.8, r'(c) Buraco na linha da frente, $b=1{,}8$'),
            (g_d, 1.55, r'(d) Reentrância e saliência, $b=1{,}55$')]


def rotulo(g, nc, r, c):
    if g[r, c] == 0:
        return f'${nc[r, c]}$'
    if g[r, c] == 1:
        m = nc[r, c]
        return '$0$' if m == 0 else (r'$b$' if m == 1 else rf'${m}b$')
    return ''


def painel(ax, g, b, titulo):
    prop, nc, nd, pay = passo_racional(g, 1.0, 0.0, b, 0.0)
    r0, r1, c0, c1 = JAN
    for r in range(r0, r1):
        for c in range(c0, c1):
            x, y = c - c0, r - r0
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=COR[g[r, c]], edgecolor='white', lw=1.0))
            ax.text(x + 0.5, y + 0.5, rotulo(g, nc, r, c), ha='center', va='center',
                    color='white', fontsize=E.TAM_ANOTACAO)
            if g[r, c] != 2 and prop[r, c] != g[r, c]:
                ax.add_patch(Rectangle((x + 0.06, y + 0.06), 0.88, 0.88, fill=False,
                                       edgecolor='#ffd400', lw=2.0, zorder=5))
    ax.set_xlim(0, c1 - c0); ax.set_ylim(r1 - r0, 0)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(titulo, fontsize=E.TAM_NUMERO)
    return prop, nc


def conferir():
    # (a) frente reta: avança para b < 5/3, parada para 5/3 < b < 2
    for b, avanca in ((1.5, True), (1.62, True), (1.7, False), (1.9, False)):
        p, *_ = passo_racional(base(), 1.0, 0.0, b, 0.0)
        assert (p[:, 12] == 0).all() == avanca and (p[:, 11] == 0).all()
    # (b) buraco atrás: bloqueia o desertor (12,12) para b > 4/3
    g = base(); g[12, 10] = 2
    assert passo_racional(g, 1, 0, 1.3, 0)[0][12, 12] == 0
    assert passo_racional(g, 1, 0, 1.5, 0)[0][12, 12] == 1
    # (c) buraco na linha da frente: o desertor (12,12) coopera para b < 2
    g = base(); g[12, 11] = 2
    assert passo_racional(g, 1, 0, 1.8, 0)[0][12, 12] == 0
    assert passo_racional(g, 1, 0, 1.8, 0)[0][11, 12] == 1
    # (d) reentrância preenchida se b < 7/5; saliência recua se b > 3/2
    g = base(); g[12, 11] = 1; g[9, 12] = 0
    assert passo_racional(g, 1, 0, 1.35, 0)[0][12, 11] == 0
    assert passo_racional(g, 1, 0, 1.45, 0)[0][12, 11] == 1
    assert passo_racional(g, 1, 0, 1.45, 0)[0][9, 12] == 0
    assert passo_racional(g, 1, 0, 1.55, 0)[0][9, 12] == 1
    # os b da figura ficam entre limiares k/m: o passo é o mesmo com P = 0 e com a punição P = 1e-5 do modelo
    for g, b, _ in casos():
        assert (passo_racional(g, 1, 0, b, 0)[0] == passo_racional(g, 1, 0, b, 1e-5)[0]).all()
    print('  condições conferidas: 5>3b, 3b>8, 4<3b, 4>2b, 7>5b, 4b>6; '
          'nos quatro painéis, o mesmo passo com P = 0 e P = 1e-5')


def main():
    conferir()
    fig, axs = plt.subplots(2, 2, figsize=(E.LARGURA, 15.5 * E.CM))
    textos = [r'desertor da fronteira coopera se $5>3b$ ($b<5/3$);' '\n'
              r'cooperador da fronteira deserta se $3b>8$ ($b>8/3$)',
              r'à frente do buraco, os cooperadores têm ganho $4$:' '\n'
              r'o desertor só coopera se $4>3b$ ($b<4/3$)',
              r'o desertor à frente do buraco explora só $2$ cooperadores:' '\n'
              r'coopera se $4>2b$ ($b<2$), embora a frente reta pare',
              r'recuo preenchido se $7>5b$ ($b<7/5$);' '\n'
              r'saliência recua se $4b>6$ ($b>3/2$)']
    for ax, (g, b, tit), txt in zip(axs.ravel(), casos(), textos):
        painel(ax, g, b, tit)
        ax.text(0.5, -0.03, txt, transform=ax.transAxes, ha='center', va='top',
                fontsize=E.TAM_ANOTACAO)
    E.salvar(fig, 'ganhos_frente')


if __name__ == '__main__':
    main()
