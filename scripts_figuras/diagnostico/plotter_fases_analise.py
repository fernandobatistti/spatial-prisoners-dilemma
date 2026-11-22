import numpy as np
import matplotlib.pyplot as plt
import os
import csv
import glob
import re
import pandas as pd
import matplotlib.ticker as ticker
from scipy.stats import linregress
import powerlaw

# ==============================================================================
# CONFIGURAÇÃO TIPOGRÁFICA (LATEX NATIVO - NÍVEL NATURE/APS)
# ==============================================================================
plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman'],
    'axes.labelsize': 14,
    'font.size': 12,
    'legend.fontsize': 11,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'savefig.format': 'pdf',  # Força a exportação em vetor de alta qualidade
    'savefig.bbox': 'tight',  # Remove margens brancas desnecessárias
    'text.latex.preamble': r'\usepackage{amsmath} \usepackage{amssymb}'
})

# ==============================================================================
# 1. CONFIGURAÇÃO DE DIRETÓRIOS E CONTROLE MANUAL DO EXPERIMENTO
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Cole o nome exato da pasta gerada pelo engine.py entre as aspas abaixo:
NOME_EXPERIMENTO = "b1.20_mutC0.0001_mutD0.0001_pbur0.407_pcoop0.000_vizmoore_upd1.00_prof1_toroide"

CAMINHO_EXPERIMENTO = os.path.join(BASE_DIR, NOME_EXPERIMENTO)

if not os.path.exists(CAMINHO_EXPERIMENTO):
    raise FileNotFoundError(f"A pasta '{NOME_EXPERIMENTO}' não foi encontrada no diretório atual. Verifique o nome.")

CAMINHO_DADOS = os.path.join(CAMINHO_EXPERIMENTO, 'data')
CAMINHO_PLOTS = os.path.join(CAMINHO_EXPERIMENTO, 'analise')
os.makedirs(CAMINHO_PLOTS, exist_ok=True)

print(f"[*] Analisando manualmente o experimento: {NOME_EXPERIMENTO}")

PASSO_LIMITE_INFERIOR = "auto"
PASSO_LIMITE_SUPERIOR = "auto"
NUM_SIMULACOES_ANALISE = "all"

ARQUIVO_CSV = os.path.join(CAMINHO_DADOS, 'termodinamica_log.csv')

def carregar_ensemble_termodinamico(pasta_L, num_simulacoes="all"):
    padrao = os.path.join(pasta_L, 'log_semente_*.csv')
    arquivos_csv = sorted(glob.glob(padrao))
    
    if not arquivos_csv: return None
        
    # --- CORREÇÃO DO BUG DA LISTA [67] ---
    if isinstance(num_simulacoes, int):
        arquivos_csv = arquivos_csv[:num_simulacoes]
    elif isinstance(num_simulacoes, list):
        # Filtra estritamente os arquivos que contenham as sementes da lista
        arquivos_csv = [arq for arq in arquivos_csv if int(re.search(r'semente_(\d+)', arq).group(1)) in num_simulacoes]
    elif num_simulacoes != "all":
        raise ValueError(f"NUM_SIMULACOES_ANALISE inválido: {num_simulacoes}")
    # -------------------------------------
        
    print(f"      Lendo {len(arquivos_csv)} arquivos CSV para compor o Ensemble...")
    
    lista_dfs = []
    tamanhos_avalanches_globais = [] 
    
    JANELA_ESTACIONARIA = 0.20 # Descartar os primeiros 20% da simulação
    
    for arq in arquivos_csv:
        # --- PREVENÇÃO CONTRA CSV CORROMPIDO ---
        try:
            df = pd.read_csv(arq, sep=';', dtype=np.float64)
        except Exception as e:
            print(f"      [!] Aviso: arquivo corrompido/truncado ignorado: {os.path.basename(arq)} ({e})")
            continue
            
        lista_dfs.append(df)
        
        # --- FÍSICA CORRETA DE AVALANCHES (Descarte do Transiente) ---
        atividade_rodada = df['atividade'].values
        corte = int(len(atividade_rodada) * JANELA_ESTACIONARIA)
        atividade_estacionaria = atividade_rodada[corte:]
        
        if len(atividade_estacionaria) < 10:
            continue
            
        limiar_qss = np.median(atividade_estacionaria)
        tamanho_atual = 0
        for atv in atividade_estacionaria:
            if atv > limiar_qss:
                tamanho_atual += (atv - limiar_qss)
            else:
                if tamanho_atual > 0:
                    tamanhos_avalanches_globais.append(tamanho_atual)
                    tamanho_atual = 0
        if tamanho_atual > 0:
            tamanhos_avalanches_globais.append(tamanho_atual)
            
    if not lista_dfs: return None
            
    df_concatenado = pd.concat(lista_dfs)
    
    # Força a conversão de tudo para número (transforma cabeçalhos duplicados em NaN)
    df_concatenado = df_concatenado.apply(pd.to_numeric, errors='coerce')
    df_medio = df_concatenado.groupby('step').mean(numeric_only=True).reset_index()
    
    t = df_medio['step'].values
    c = df_medio['frac_c'].values
    d = df_medio['frac_d'].values
    p = df_medio['porosidade_p'].values
    rg2 = df_medio['rg2'].values
    anisotropia = df_medio['anisotropia'].values
    msd = df_medio['msd'].values
    
    # --- NOVO: Leitura Segura da Topologia Newman-Ziff ---
    # Usa .get() para não quebrar o plotter caso leia um CSV antigo que não tinha essa coluna
    percola_x = df_medio.get('percola_x', pd.Series(np.zeros(len(t)))).values
    percola_y = df_medio.get('percola_y', pd.Series(np.zeros(len(t)))).values
    percola = (percola_x > 0.5) | (percola_y > 0.5)
    
    # Retorna o conjunto de tamanhos bruto em vez da atividade média
    return t, c, d, p, rg2, anisotropia, msd, tamanhos_avalanches_globais, percola

def carregar_todos_os_tamanhos():
    """Busca automaticamente as subpastas L_101, L_201 e extrai as médias do ensemble."""
    padrao_pastas = os.path.join(CAMINHO_DADOS, 'L_*')
    pastas_L = glob.glob(padrao_pastas)
    dados_por_L = {}
    
    for pasta in pastas_L:
        nome_pasta = os.path.basename(pasta)
        match = re.search(r'L_(\d+)', nome_pasta)
        if match:
            L = int(match.group(1))
            print(f"  Encontrada rede L = {L}. Montando estatística de grupo...")
            
            resultado = carregar_ensemble_termodinamico(pasta, NUM_SIMULACOES_ANALISE)
            if resultado is not None:
                t, c, d, p, rg2, aniso, msd, atv, percola = resultado
                dados_por_L[L] = {'t': t, 'c': c, 'd': d, 'p': p, 'rg2': rg2, 'aniso': aniso, 'msd': msd, 'atv': atv, 'percola': percola}
                
    return dados_por_L

def plotar_serie_temporal(t, c, d, p, L):
    plt.figure(figsize=(10, 6))
    
    # Como a porosidade é constante (desordem temperada), extraímos a média para o rótulo
    p_medio = np.mean(p)
    
    # --- Renormalização pelo Espaço Vital ---
    espaco_vital = 1.0 - p
    espaco_vital = np.where(espaco_vital <= 0, 1e-9, espaco_vital) # Proteção de segurança
    
    c_renormalizado = c / espaco_vital
    d_renormalizado = d / espaco_vital
    # ----------------------------------------------
    
    # Janela para capturar a flutuação estatística
    janela = min(10, max(1, len(t) // 20)) 
    
    c_series = pd.Series(c_renormalizado)
    c_mean = c_series.rolling(window=janela, min_periods=1).mean()
    c_std = c_series.rolling(window=janela, min_periods=1).std().fillna(0)
    
    d_series = pd.Series(d_renormalizado)
    d_mean = d_series.rolling(window=janela, min_periods=1).mean()
    d_std = d_series.rolling(window=janela, min_periods=1).std().fillna(0)
    
    # Plot das médias
    plt.plot(t, c_mean, label=r'Cooperadores ($\langle \rho_c \rangle$ efetivo)', color='#1f77b4', linewidth=2)
    plt.plot(t, d_mean, label=r'Desertores ($\langle \rho_d \rangle$ efetivo)', color='#d62728', linewidth=2)
    
    # Plot das sombras de flutuação (Sombreado do Desvio Padrão)
    plt.fill_between(t, c_mean - c_std, c_mean + c_std, color='#1f77b4', alpha=0.3)
    plt.fill_between(t, d_mean - d_std, d_mean + d_std, color='#d62728', alpha=0.3)
    
    # --- NOVO: Título enriquecido com o parâmetro topológico ---
    plt.title(fr'Equilíbrio em Redes $L = {L} \times {L}$', fontsize=16, pad=15)
    
    plt.xlabel('Tempo (Passos de Monte Carlo)', fontsize=14)
    plt.ylabel('Fração do Espaço Habitável', fontsize=14)
    
    plt.ylim(0, 1.02)
    plt.xlim(0, max(t))

    # --- AJUSTE DE ESCALA FINA NO EIXO Y ---
    ax = plt.gca()
    
    # Rótulos numéricos principais a cada 0.05 (0.00, 0.05, 0.10, ..., 1.00)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    
    # Subdivisões finas da grade a cada 0.01 (para leitura visual precisa)
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    
    # Formata os rótulos para sempre exibir duas casas decimais
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

    # Grades diferenciadas: principal mais visível, secundária suave
    ax.grid(True, which='major', linestyle=':', alpha=0.7, color='gray')
    ax.grid(True, which='minor', linestyle=':', alpha=0.3, color='gray')
    # ---------------------------------------
    
    # --- NOVO: Caixa de texto âncora ---
    texto_params = fr'Porosidade: $p = {p_medio*100:.1f}\%$'
    # Posicionado no centro-esquerda para não sobrepor o fim das curvas
    plt.text(0.03, 0.50, texto_params, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9)) 
    
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='upper right', fontsize=12, framealpha=0.9)
    
    caminho_saida = os.path.join(CAMINHO_PLOTS, f'serie_temporal_fracoes_L{L}.png')
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=300)
    plt.close()

# ==============================================================================
# 3. EXTRAÇÃO DO EXPOENTE DINÂMICO (COM EIXOS DE PAPEL LOG-LOG)
# ==============================================================================
def autodetectar_estagnacao_plato(rg2_val, janela=50):
    """Retorna o ÍNDICE onde o platô estacionário se inicia."""
    if len(rg2_val) < janela:
        return len(rg2_val)
        
    kernel = np.ones(janela) / janela
    rg2_smooth = np.convolve(rg2_val, kernel, mode='same')
    rg2_max = np.max(rg2_smooth)
    limiar_plato = 0.98 * rg2_max
    
    idx_plato = np.argmax(rg2_smooth >= limiar_plato)
    if idx_plato < len(rg2_val) * 0.1:
        return len(rg2_val)
        
    return idx_plato

def plotar_lei_potencia_rg2(t, rg2, percola, limite_inf, limite_sup, L):
    mask_validos = (t > 0) & (~np.isnan(rg2)) & (rg2 > 0)
    t_val = t[mask_validos]
    rg2_val = rg2[mask_validos]
    percola_val = percola[mask_validos]
    
    if len(t_val) < 10:
        print("Dados insuficientes para calcular regressão do Raio de Giração.")
        return

    # =========================================================================
    # DEFINIÇÃO DOS LIMITES DA REGIÃO DE EXPANSÃO FRACTAL
    # =========================================================================
    # 1. Limite Inferior (Fundo do Vale)
    if limite_inf == "auto":
        rg2_smooth = np.convolve(rg2_val, np.ones(30)/30, mode='same')
        idx_minimo = np.argmin(rg2_smooth)
        idx_inicio_fit = idx_minimo + int(len(rg2_val) * 0.02)
        if idx_inicio_fit >= len(rg2_val): 
            idx_inicio_fit = idx_minimo
    else:
        indices_validos = np.where(t_val >= limite_inf)[0]
        idx_inicio_fit = indices_validos[0] if len(indices_validos) > 0 else 0

    # 2. Limite Superior (Saturação Topológica Newman-Ziff)
    if limite_sup == "auto":
        indices_percolados = np.where(percola_val)[0]
        if len(indices_percolados) > 0:
            idx_fim_fit = indices_percolados[0] # Exato milissegundo em que a colônia fecha o anel
        else:
            idx_fim_fit = autodetectar_estagnacao_plato(rg2_val)
    else:
        indices_validos = np.where(t_val <= limite_sup)[0]
        idx_fim_fit = indices_validos[-1] + 1 if len(indices_validos) > 0 else len(t_val)

    if idx_inicio_fit >= idx_fim_fit:
        idx_inicio_fit, idx_fim_fit = 0, len(t_val)

    # 3. Fatiamento
    t_transiente = t_val[:idx_inicio_fit]
    rg2_transiente = rg2_val[:idx_inicio_fit]
    
    t_expansao = t_val[idx_inicio_fit:idx_fim_fit]
    rg2_expansao = rg2_val[idx_inicio_fit:idx_fim_fit]
    
    t_plato = t_val[idx_fim_fit:]
    rg2_plato = rg2_val[idx_fim_fit:]

    fig, ax = plt.subplots(figsize=(10, 8))
    texto_eq = ""

    # --- AJUSTE REGIME 1: TRANSIENTE INICIAL ---
    if len(t_transiente) > 2:
        slope1, intercept1, r_value1, _, std_err1 = linregress(np.log10(t_transiente), np.log10(rg2_transiente))
        reta1 = (10**intercept1) * (t_transiente ** slope1)
        ax.scatter(t_transiente, rg2_transiente, color='gray', alpha=0.4, s=15, label='R1: Transiente')
        ax.plot(t_transiente, reta1, color='blue', linestyle='--', linewidth=2, label=fr'Ajuste R1 ($\alpha_1={slope1:.2f}$)')
        texto_eq += fr'Transiente: $\alpha_1 = {slope1:.3f} \pm {std_err1:.3f}$ ($R^2={r_value1**2:.2f}$)' + '\n'

    # --- AJUSTE REGIME 2: EXPANSÃO FRACTAL (MÉTRICA PURA) ---
    if len(t_expansao) > 2:
        slope2, intercept2, r_value2, _, std_err2 = linregress(np.log10(t_expansao), np.log10(rg2_expansao))
        reta2 = (10**intercept2) * (t_expansao ** slope2)
        ax.scatter(t_expansao, rg2_expansao, color='black', alpha=0.8, s=25, label='R2: Expansão Fractal')
        ax.plot(t_expansao, reta2, color='red', linewidth=3, label=fr'Ajuste R2 ($\alpha_2={slope2:.2f}$)')
        texto_eq += fr'Expansão: $\alpha_2 = {slope2:.3f} \pm {std_err2:.3f}$ ($R^2={r_value2**2:.2f}$)' + '\n'

    # --- AJUSTE REGIME 3: RUÍDO TOPOLÓGICO PÓS-PERCOLAÇÃO ---
    if len(t_plato) > 0:
        # Pinta de cinza o ruído do limite do toroide
        ax.scatter(t_plato, rg2_plato, color='lightgray', alpha=0.3, s=10, label='R3: Saturação (Topologia Fechada)')
        texto_eq += r'Estacionário: Saturação Topológica (Ignorado)' + '\n'

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.ticklabel_format(style='plain', axis='both')

    ax.text(0.05, 0.95, texto_eq.strip(), transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    ax.set_title(r'Dinâmica de Espalhamento ($R_g^2$ vs $t$): Crossover de Regimes', fontsize=16, pad=15)
    ax.set_xlabel('Tempo (Passos de Monte Carlo)', fontsize=14)
    ax.set_ylabel('Raio de Giração ao Quadrado ($R_g^2$)', fontsize=14)

    ax.grid(True, which="both", linestyle='--', alpha=0.5)
    ax.legend(loc='lower right', fontsize=11)

    caminho_saida = os.path.join(CAMINHO_PLOTS, f'espalhamento_papel_loglog_L{L}.png')
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=300)
    plt.close()
    print(f"Gráfico de Crossover Dinâmico (Lei de Potência) exportado para: {caminho_saida}")

# ==============================================================================
# 3.5 COMPARAÇÃO DE DISPERSÃO: MSD vs RAIO DE GIRAÇÃO
# ==============================================================================
def plotar_comparacao_msd_rg2(t, msd, rg2, percola, L):
    mask_validos = (t > 0) & (~np.isnan(rg2)) & (rg2 > 0) & (~np.isnan(msd))
    t_val = t[mask_validos]
    rg2_val = rg2[mask_validos]
    msd_val = msd[mask_validos]
    percola_val = percola[mask_validos]
    
    if len(t_val) < 10:
        return
        
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plota a fase viva (Pré-Percolação) com cores fortes
    mask_pre = ~percola_val
    ax.scatter(t_val[mask_pre], rg2_val[mask_pre], color='#1f77b4', alpha=0.7, s=15, label=r'Raio de Giração ($R_g^2$) - Expansão')
    ax.scatter(t_val[mask_pre], msd_val[mask_pre], color='#d62728', alpha=0.5, s=15, label=r'MSD do CM ($\langle r^2 \rangle$) - Expansão')
    
    # Plota a fase morta (Saturada) como fumaça cinza ao fundo
    mask_pos = percola_val
    if np.any(mask_pos):
        ax.scatter(t_val[mask_pos], rg2_val[mask_pos], color='gray', alpha=0.2, s=10, label='Saturação Topológica')
        ax.scatter(t_val[mask_pos], msd_val[mask_pos], color='gray', alpha=0.2, s=10)
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    ax.set_title(r'Expansões Populacionais', fontsize=16, pad=15)
    ax.set_xlabel('Tempo (Passos de Monte Carlo)', fontsize=14)
    ax.set_ylabel('Dispersão Espacial', fontsize=14)
    
    ax.grid(True, which="both", linestyle='--', alpha=0.5)
    ax.legend(loc='upper left', fontsize=12)
    
    caminho_saida = os.path.join(CAMINHO_PLOTS, f'comparativo_msd_rg2_L{L}.png')
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=300)
    plt.close()
    print(f"Gráfico Comparativo MSD/Rg2 exportado para: {caminho_saida}")

# ==============================================================================
# 3.6 ESTATÍSTICA DE AVALANCHES E LEI DE POTÊNCIA (MÉTODO CCDF)
# ==============================================================================
def plotar_distribuicao_avalanches(tamanhos_avalanches, L):
    tamanhos_avalanches = np.array(tamanhos_avalanches)
    if len(tamanhos_avalanches) < 10:
        print("Cascatas insuficientes para plotar PDF de Avalanches.")
        return
        
    # Utilizando o pacote powerlaw para estatística robusta (Clauset et al., 2009)
    try:
        # discrete=True porque os tamanhos de avalanches são contáveis (inteiros)
        fit = powerlaw.Fit(tamanhos_avalanches, discrete=True) 
    except Exception as e:
        print(f"Erro ao ajustar lei de potência: {e}")
        return

    tau = fit.power_law.alpha
    std_err = fit.power_law.sigma
    s_min = fit.power_law.xmin

    # Compara Lei de Potência vs Log-Normal (Razão de Verossimilhança)
    R, p = fit.distribution_compare('power_law', 'lognormal', normalized_ratio=True)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plota os dados empíricos (CCDF)
    fit.plot_ccdf(ax=ax, color='purple', marker='.', linestyle='none', markersize=8, alpha=0.6, label='Dados Empíricos')
    
    # Plota o ajuste teórico a partir do xmin ótimo (encontrado via Kolmogorov-Smirnov)
    fit.power_law.plot_ccdf(ax=ax, color='red', linestyle='--', linewidth=2.5, label=fr'Ajuste MLE ($\tau = {tau:.2f}$)')
    
    ax.set_title(r'Distribuição de Avalanches Evolutivas (MLE / KS)', fontsize=16, pad=15)
    ax.set_xlabel('Tamanho da Avalanche ($s$)', fontsize=14)
    ax.set_ylabel(r'Probabilidade Acumulada $P(S \geq s)$', fontsize=14)
    
    # Monta a caixa de texto rigorosa
    texto_eq = fr'Expoente MLE: $\tau = {tau:.3f} \pm {std_err:.3f}$' + '\n'
    texto_eq += fr'Corte KS ($s_{{min}}$): {s_min:.2f}' + '\n'
    
    if R > 0 and p < 0.05:
        texto_eq += fr'Lei de Potência (vs Log-Normal): Forte ($p={p:.3f}$)'
    elif p >= 0.1:
        texto_eq += fr'Lei de Potência: Não Rejeitada ($p={p:.3f}$)'
    else:
        texto_eq += fr'Sinal de Lei de Potência: Inconclusivo ($p={p:.3f}$)'

    ax.text(0.05, 0.15, texto_eq, transform=ax.transAxes, fontsize=12,
            verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    ax.grid(True, which="both", linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize=12)
    
    caminho_saida = os.path.join(CAMINHO_PLOTS, f'distribuicao_avalanches_L{L}_CCDF.pdf')
    plt.tight_layout()
    plt.savefig(caminho_saida, format='pdf', dpi=300)
    plt.close()
    print(f"Gráfico de Avalanches (powerlaw) exportado para: {caminho_saida}")

def main():
    print("Iniciando a extração da mecânica estatística...")
    
    dados_por_L = carregar_todos_os_tamanhos()
    
    if not dados_por_L:
        print("ERRO FATAL: Nenhum arquivo CSV encontrado na pasta data.")
        print("Execute o motor termodinâmico primeiro (engine.py).")
        return
        
    for L, dados in dados_por_L.items():
        print(f"\n--- Processando Análise para L = {L} ---")
        t = dados['t']
        c = dados['c']
        d = dados['d']
        p = dados['p']
        rg2 = dados['rg2']
        msd = dados['msd']
        atividade = dados['atv']
        percola = dados['percola'] # A nova chave que carrega o Newman-Ziff
        
        # O plotter agora gera apenas a termodinâmica robusta e a cinemática espacial
        plotar_serie_temporal(t, c, d, p, L)
        plotar_lei_potencia_rg2(t, rg2, percola, PASSO_LIMITE_INFERIOR, PASSO_LIMITE_SUPERIOR, L)
        plotar_comparacao_msd_rg2(t, msd, rg2, percola, L)
        plotar_distribuicao_avalanches(atividade, L)
        
    print("\nAnálise estatística e cinemática concluída com sucesso.")

if __name__ == "__main__":
    main()