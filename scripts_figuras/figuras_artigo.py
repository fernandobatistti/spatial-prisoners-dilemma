"""
Figuras do artigo (artigo_PRE/figs), em inglês, com ponto decimal e na largura das colunas da
Physical Review E, desenhadas pelos MESMOS scripts e dados das figuras da dissertação.

    python figuras_artigo.py              # as dez figuras do artigo (alguns minutos; nada simula em volume)
    python figuras_artigo.py --textos     # também imprime, figura a figura, cada texto e a sua tradução

Como funciona: o programa ajusta o módulo estilo e roda cada script da dissertação listado em
SCRIPTS. Quando um script chama E.salvar(fig, nome) e o nome está em FIGURAS, os textos da figura
são traduzidos pela tabela TRADUCAO, a vírgula decimal vira ponto e a figura é gravada em
../artigo_PRE/figs com o nome usado no artigo. As figuras da dissertação NÃO são regravadas: as que
não estão em FIGURAS são descartadas. Os scripts regravam, com o mesmo conteúdo, os arquivos de
resultado que já gravavam (analise_tabela.txt, analise_resumo.json e tab_5_11_expoentes.txt).

As duas figuras do limiar com sete tamanhos (o diagrama em degraus e os estimadores contra L) vêm de
fig_5_02_diagrama_limiar.py e fig_5_03_estimadores_L.py, que só leem
resultados_verificacao/tabelas_limiar.json (rode antes  python tabelas_limiar.py, se ele não existir).

Ajustes de estilo, só nesta execução:
  - largura de \\textwidth do artigo, 17,8 cm (duas colunas), no lugar dos 16 cm da dissertação;
    as alturas e os tamanhos de fonte (9, 8 e 7,5 pt) ficam os da dissertação;
  - nas três realizações, a legenda das cores vai para baixo do gráfico;
  - no painel (d) do expoente de espalhamento, os nomes das referências ganham fundo branco;
  - ponto decimal em todos os números (eixos, títulos e legendas).
Ao final, o programa avisa se algum texto ainda tem palavras em português.
"""
import os
import re
import runpy
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
os.chdir(AQUI)

import matplotlib                                   # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                     # noqa: E402
import matplotlib.ticker as mticker                 # noqa: E402
from matplotlib.text import Text                    # noqa: E402

import estilo as E                                  # noqa: E402

SAIDA = os.path.normpath(os.path.join(AQUI, '..', 'artigo_PRE', 'figs'))
LARGURA_ARTIGO = 17.8 * E.CM          # \textwidth da Physical Review E (duas colunas)
COLUNA_ARTIGO = 8.6 * E.CM            # \columnwidth

# script da dissertação -> figuras que ele desenha e que entram no artigo
SCRIPTS = ['fig_2_27_28_limiares.py', 'fig_2_24_ganhos_frente.py', 'fig_5_01_03_limiar_dinamico.py',
           'fig_5_02_diagrama_limiar.py', 'fig_5_03_estimadores_L.py',
           'fig_5_04_razoes_criticas.py', 'fig_5_04b_decisao_local.py', 'fig_5_05_frente_queima.py',
           'fig_5_05b_expoente_espalhamento.py']
# nome na dissertação -> (nome no artigo, tamanho novo em cm ou None)
FIGURAS = {
    'limiares_eixo': ('fig_regimes_axis', None),
    'limiares_exemplos': ('fig_regimes_examples', (17.8, 7.4)),
    'ganhos_frente': ('fig_front_payoffs', None),
    'analise_3_alcance': ('fig_reach', None),
    'limiar_diagrama': ('fig_staircase', None),
    'limiar_tamanho_finito': ('fig_convergence', None),
    'mecanismo_1_razoes': ('fig_decisive_ratios', None),
    'par_8_5': ('fig_pair_8_5', None),
    'espalhamento_1_series': ('fig_front_burning', None),
    'espalhamento_3_expoente': ('fig_spreading', None),
}

def _legenda_embaixo(fig, ax=None, ncol=1):
    """refaz a legenda (de ax ou da figura) fora dos eixos, embaixo, sem cobrir os dados"""
    leg = ax.get_legend() if ax is not None else (fig.legends[0] if fig.legends else None)
    if leg is None:
        return
    alcas = getattr(leg, 'legend_handles', None) or getattr(leg, 'legendHandles', [])
    rotulos = [t.get_text() for t in leg.get_texts()]
    leg.remove()
    try:                                            # matplotlib 3.7 ou mais novo
        fig.legend(alcas, rotulos, loc='outside lower center', ncol=ncol, frameon=False)
    except ValueError:                              # versões antigas: logo abaixo dos eixos
        fig.legend(alcas, rotulos, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=ncol,
                   frameon=False)


def _ajuste_exemplos(fig):
    """as três realizações: a legenda das cores passa para baixo, sem cobrir os rótulos"""
    _legenda_embaixo(fig, None, ncol=3)


def _ajuste_espalhamento(fig):
    """as referências do painel (d) ganham fundo branco, para não sumirem sob as curvas"""
    for ax in fig.axes:
        for t in ax.texts:
            t.set_bbox(dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.85))
            t.set_zorder(10)


AJUSTES = {'limiares_exemplos': _ajuste_exemplos, 'espalhamento_3_expoente': _ajuste_espalhamento}

# Tradução, aplicada em ordem (as frases longas antes das palavras soltas que elas contêm).
TRADUCAO = [
    # Figura 2.24 (ganhos na frente)
    ('Frente reta', 'Straight front'),
    ('Buraco atrás da frente', 'Hole behind the front'),
    ('Buraco na linha da frente', 'Hole in the front line'),
    ('Reentrância e saliência', 'Notch and protrusion'),
    ('desertor da fronteira coopera se', 'front defector cooperates if'),
    ('cooperador da fronteira deserta se', 'front cooperator defects if'),
    ('o desertor à frente do buraco explora só $2$ cooperadores:',
     'the defector facing the hole exploits only $2$ cooperators:'),
    ('coopera se $4>2b$ ($b<2$), embora a frente reta pare',
     'it cooperates if $4>2b$ ($b<2$), although a straight front stops'),
    ('recuo preenchido se', 'notch filled if'),
    ('saliência recua se', 'protrusion retreats if'),
    ('à frente do buraco, os cooperadores têm ganho $4$:', 'in front of the hole, cooperators earn $4$:'),
    ('o desertor só coopera se', 'the defector cooperates only if'),
    # Figuras 2.26 e 2.27 (os regimes)
    ('a invasão avança', 'the invasion advances'),
    ('o substrato percola,\nmas a invasão para', 'the substrate percolates,\nbut the invasion stops'),
    ('o substrato se fragmenta', 'the substrate fragments'),
    ('substrato\nfragmentado', 'fragmented\nsubstrate'),
    ('aprisionamento', 'pinning'),
    ('a colônia alcança a borda em', 'the colony reaches the boundary at'),
    ('a colônia ancora em', 'the colony pins at'),
    ('a colônia indecisa em', 'undecided at'),
    ('Cooperador', 'Cooperator'),
    ('Desertor', 'Defector'),
    ('Buraco', 'Hole'),
    # Figuras 5.1 a 5.3 (o limiar)
    ('(a) todos os valores de $b$', '(a) all values of $b$'),
    ('(b) entre $1$ e $4/3$', '(b) between $1$ and $4/3$'),
    ('(c) entre $4/3$ e $5/3$', '(c) between $4/3$ and $5/3$'),
    ('até a cota sem teto', 'up to the limit-free bound'),
    ('intervalo sem ajuste', 'fit-free interval'),
    ('estimativa, sete tamanhos', 'estimate, seven sizes'),
    (r'estimativa, $L\le401$', r'estimate, $L\le401$'),
    ('estimativa de ponto', 'point estimate'),
    ('Tamanho da rede', 'Lattice size'),
    ('Varredura grosseira', 'Coarse sweep'),
    ('sementes por ponto', 'realizations per point'),
    ('(estimativa superior)', '(upper estimate)'),
    ('cruzamento do território\n(estimativa inferior)', 'territory crossing\n(lower estimate)'),
    ('incerteza sistemática', 'systematic uncertainty'),
    ('ajuste $p_{1/2}', 'fit $p_{1/2}'),
    ('(barra larga: intervalo $k/m$)', '(wide bar: interval $k/m$)'),
    ('estimativa inferior (cruzamento)', 'lower estimate (crossing)'),
    ('estimativa superior ($p_{1/2}$ extrapolado)', 'upper estimate (extrapolated $p_{1/2}$)'),
    ('limiar geométrico (Moore)', 'geometric threshold (Moore)'),
    ('sem invasão', 'no invasion'),
    ('invasão', 'invasion'),
    ('Fração de buracos', 'Fraction of holes'),
    ('Tentação', 'Temptation'),
    (r'\mathrm{alc}', r'\mathrm{reach}'),
    # Figura 5.4 (razões decisivas)
    ('Razão crítica', 'Critical ratio'),
    (r'\% das mudanças de estratégia', r'\% of strategy changes'),
    (r'\% das realizações', r'\% of realizations'),
    # Figura 5.6 (o par dos dois lados de 8/5)
    ('comum aos dois', 'common to both'),
    ('ancora em', 'pins at'),
    ('invade em', 'invades at'),
    # Figuras 5.7 e 5.8 (frente e queima)
    ('Massa: frente (cheio) e queima (pontilhado)', 'Mass: front (solid) and burning (dotted)'),
    ('Alcance quadrático, até o corte de validade', 'Mean squared distance, up to the validity cut'),
    ('Razão frente/queima', 'Front/burning ratio'),
    ('Fragmentação da colônia', 'Fragmentation of the colony'),
    ('Pedaços da colônia', 'Pieces of the colony'),
    ('balístico, rede limpa', 'ballistic, clean lattice'),
    ('queima,', 'burning,'),
    ('difusivo', 'diffusive'),
    (r'\mathrm{queima}', r'\mathrm{burn}'),
    ('Tempo', 'Time'),
]
# textos que só se traduzem inteiros (palavras soltas que também aparecem dentro de outras frases)
EXATAS = {'ajuste': 'fit', 'cruzamento': 'crossing'}
_PORTUGUES = re.compile(r'[ãõçáéíóúâêôàÃÕÇÁÉÍÓÚÂÊÔÀ]|\b(de|da|do|das|dos|em|com|sem|se|só|frente|queima|'
                        r'colônia|buracos?|razão|limiar|realizações|mudanças|estimativa|ajuste|tempo)\b')
MOSTRAR = '--textos' in sys.argv
avisos = []


def traduzir(s):
    if not s:
        return s
    if s in EXATAS:
        return EXATAS[s]
    for pt, en in TRADUCAO:
        s = s.replace(pt, en)
    return s.replace('{,}', '.')


def sem_math(s):
    """o texto fora de $...$, para procurar palavras em português"""
    return re.sub(r'\$[^$]*\$', ' ', s)


# ----------------------------------------------------------------- ajustes do módulo estilo
def num(x, casas=None):
    return f"{x:.{casas}f}" if casas is not None else f"{x:g}"


def virgula(*axs, eixos='xy'):
    """no artigo: ponto decimal, com a mesma formatação dos eixos da dissertação"""
    for ax in axs:
        for e in eixos:
            eixo = ax.xaxis if e == 'x' else ax.yaxis
            if eixo.get_scale() == 'linear':
                f = mticker.ScalarFormatter(useMathText=True)
                f.set_useOffset(False)
                eixo.set_major_formatter(f)


def log_decimal(ax, eixo='y'):
    e = ax.yaxis if eixo == 'y' else ax.xaxis
    e.set_major_formatter(mticker.FuncFormatter(lambda v, p: f'${num(v)}$'))
    e.set_minor_formatter(mticker.FuncFormatter(lambda v, p: f'${num(v)}$'))


def _traduzir_formatador(eixo):
    for qual in ('major', 'minor'):
        f = eixo.get_major_formatter() if qual == 'major' else eixo.get_minor_formatter()
        if isinstance(f, mticker.FixedFormatter):
            f.seq = [traduzir(x) for x in f.seq]
        elif isinstance(f, mticker.FuncFormatter) and not getattr(f, '_traduzido', False):
            g = mticker.FuncFormatter(lambda v, p, h=f.func: traduzir(h(v, p)))
            g._traduzido = True
            (eixo.set_major_formatter if qual == 'major' else eixo.set_minor_formatter)(g)


def salvar(fig, nome, recortar=True):
    if nome not in FIGURAS:
        plt.close(fig)
        print(f'  (figura {nome} da dissertação: não entra no artigo, descartada)')
        return None
    novo, tamanho = FIGURAS[nome]
    if tamanho is not None:
        fig.set_size_inches(tamanho[0] * E.CM, tamanho[1] * E.CM)
    if nome in AJUSTES:
        AJUSTES[nome](fig)
    for ax in fig.axes:
        _traduzir_formatador(ax.xaxis)
        _traduzir_formatador(ax.yaxis)
    fig.canvas.draw()                               # cria os rótulos dos eixos, para conferir
    vistos = []
    for t in fig.findobj(Text):
        s = t.get_text()
        if not s or not s.strip():
            continue
        s2 = traduzir(s)
        if s2 != s:
            t.set_text(s2)
        vistos.append((s, s2))
        if _PORTUGUES.search(sem_math(s2)):
            avisos.append(f'{novo}: {s2!r}')
    if MOSTRAR:
        print(f'  textos de {novo}:')
        for s, s2 in sorted(set(vistos)):
            print(f'     {s!r}\n        -> {s2!r}' if s != s2 else f'     {s!r}')
    os.makedirs(SAIDA, exist_ok=True)
    caminho = os.path.join(SAIDA, f'{novo}.pdf')
    with plt.rc_context({'savefig.bbox': 'tight' if recortar else 'standard'}):
        fig.savefig(caminho, format='pdf')
    plt.close(fig)
    print(f'  -> {os.path.relpath(caminho)}')
    return caminho


E.LARGURA = LARGURA_ARTIGO
E.num = num
E.virgula = virgula
E.log_decimal = log_decimal
E.salvar = salvar


def main():
    print(f'Figuras do artigo em {SAIDA}')
    for script in SCRIPTS:
        print(f'\n=== {script}')
        sys.argv = [script]
        try:
            runpy.run_path(os.path.join(AQUI, script), run_name='__main__')
        except SystemExit:
            pass
        plt.close('all')
    faltam = [n for n, _ in FIGURAS.values() if not os.path.exists(os.path.join(SAIDA, f'{n}.pdf'))]
    print('\n' + '=' * 80)
    print(f'{len(FIGURAS) - len(faltam)} de {len(FIGURAS)} figuras gravadas em {SAIDA}')
    if faltam:
        print('FALTAM: ' + ', '.join(faltam))
    if avisos:
        print('TEXTOS COM PALAVRAS EM PORTUGUÊS (mande esta saída):')
        for a in avisos:
            print('   ' + a)
    else:
        print('nenhum texto em português nas figuras')


if __name__ == '__main__':
    main()
