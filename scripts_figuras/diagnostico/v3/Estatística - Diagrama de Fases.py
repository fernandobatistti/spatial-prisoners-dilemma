import numpy as np
import matplotlib.pyplot as plt
import os
import matplotlib.colors as mcolors
from scipy.ndimage import convolve

# ==========================================
# 1. PARÂMETROS DO EXPERIMENTO BATCH
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dimensões e Tempo
ROWS, COLS = 100, 100
STEPS = 1000               
NUM_SIMULACOES = 50       

# Resolução Perfeita da Varredura
RES_B = 36  # Varia de 1.00 até 1.70 (Passo exato de 0.02)
RES_P = 44  # Varia de 0.00 até 0.43 (Passo exato de 0.01)

B_VALS = np.linspace(1.0, 1.7, RES_B)      
P_VALS = np.linspace(0.00, 0.43, RES_P)     

# Geometria e Matriz de Interação
ESTRATEGIA_MAR = 1       
ESTRATEGIA_INVASOR = 0   
INDICE_BURACO = 2        
NUM_STRATEGIES = 2

CONFIG_INVASORES = [{"tipo": "cartesiano", "x": 0, "y": 0, "tamanho": 9}]

KERNEL_INTERACAO = np.array([
    [1, 1, 1],
    [1, 0, 1],
    [1, 1, 1]
], dtype=np.int32)

DIRECTIONS = [
    (0,0), (-1,0), (1,0), (0,-1), (0,1), 
    (-1,-1), (-1,1), (1,-1), (1,1)
]

# ==========================================
# 2. FUNÇÕES DE SUPORTE
# ==========================================
def coordenadas_para_matriz(config):
    centro_x, centro_y = (COLS - 1) / 2.0, (ROWS - 1) / 2.0
    x, y, tamanho = config["x"], config["y"], config["tamanho"]
    start_c = int(round(centro_x + x - (tamanho - 1) / 2.0))
    start_r = int(round(centro_y - y - (tamanho - 1) / 2.0))
    return start_r, start_c

def inicializar_tabuleiro(p_buracos):
    grid = np.full((ROWS, COLS), ESTRATEGIA_MAR, dtype=np.int32)
    hole_mask = np.zeros((ROWS, COLS), dtype=bool)
    
    for inv in CONFIG_INVASORES:
        start_r, start_c = coordenadas_para_matriz(inv)
        tamanho = inv["tamanho"]
        for r in range(start_r, start_r + tamanho):
            for c in range(start_c, start_c + tamanho):
                grid[r % ROWS, c % COLS] = ESTRATEGIA_INVASOR
                
    if p_buracos > 0:
        hole_mask = (np.random.rand(ROWS, COLS) < p_buracos)
        
    grid[hole_mask] = INDICE_BURACO
    total_celulas_uteis = ROWS * COLS - np.sum(hole_mask)
    
    return grid, hole_mask, total_celulas_uteis

# ==========================================
# 3. O MOTOR ISOLADO (O NÚCLEO DE HPC)
# ==========================================
def simular_cenario(b, p_buracos, taxa_mutacao):
    fração_cooperadores_final = 0.0
    
    for sim in range(NUM_SIMULACOES):
        grid, hole_mask, total_uteis = inicializar_tabuleiro(p_buracos)
        
        if total_uteis == 0:
            continue
            
        for t in range(STEPS):
            is_s0 = (grid == ESTRATEGIA_INVASOR).astype(np.int32)
            is_s1 = (grid == ESTRATEGIA_MAR).astype(np.int32)
            
            n_s0 = convolve(is_s0, KERNEL_INTERACAO, mode='wrap')
            n_s1 = convolve(is_s1, KERNEL_INTERACAO, mode='wrap')
            
            payoffs = np.zeros((ROWS, COLS), dtype=np.float64)
            payoffs += is_s0 * (n_s0 * 1.0) 
            # Artefato de desempate corrigido rigorosamente (0.01 para Desertores Isolados)
            payoffs += is_s1 * (n_s0 * b + n_s1 * 0.01)
            
            payoff_stack = np.empty((len(DIRECTIONS), ROWS, COLS), dtype=np.float64)
            strat_stack = np.empty((len(DIRECTIONS), ROWS, COLS), dtype=np.int32)
            
            for i, (dx, dy) in enumerate(DIRECTIONS):
                payoff_stack[i] = np.roll(np.roll(payoffs, dx, axis=0), dy, axis=1)
                strat_stack[i] = np.roll(np.roll(grid, dx, axis=0), dy, axis=1)
                
            payoff_stack[strat_stack == INDICE_BURACO] = -np.inf 
            
            # --- SELEÇÃO RACIONAL ---
            best_idx = np.argmax(payoff_stack - strat_stack * 1e-10, axis=0)
            proposed_grid_rational = np.choose(best_idx, strat_stack)
            
            # --- APLICAÇÃO DA MUTAÇÃO SIMÉTRICA (RUÍDO DE AXELROD) ---
            proposed_grid_mutated = (proposed_grid_rational + 1) % NUM_STRATEGIES
            rand_matrix = np.random.rand(ROWS, COLS)
            
            mutate_c = (grid == ESTRATEGIA_INVASOR) & (rand_matrix < taxa_mutacao)
            mutate_d = (grid == ESTRATEGIA_MAR) & (rand_matrix < taxa_mutacao)
            mutation_mask = mutate_c | mutate_d
            
            proposed_grid = np.where(mutation_mask, proposed_grid_mutated, proposed_grid_rational)
            
            # Reassegura os obstáculos topológicos fractais
            proposed_grid[hole_mask] = INDICE_BURACO 
            grid = proposed_grid
            
        cooperadores_vivos = np.sum(grid == ESTRATEGIA_INVASOR)
        fração_cooperadores_final += (cooperadores_vivos / total_uteis)
        
    return fração_cooperadores_final / NUM_SIMULACOES

# ==========================================
# 4. A VARREDURA MESTRA BATCH (NOTURNA)
# ==========================================
def main():
    # As 4 fatias termodinâmicas do seu universo
    LISTA_MUTACOES = [0.000, 0.001, 0.005, 0.020]
    
    total_diagramas = len(LISTA_MUTACOES)
    pontos_por_diagrama = RES_B * RES_P
    
    print("=" * 60)
    print(f"INICIANDO BATCH NOTURNO DE SIMULAÇÕES TERMODINÂMICAS")
    print(f"Diagramas a gerar: {total_diagramas}")
    print(f"Malha por diagrama: {RES_B}x{RES_P} ({pontos_por_diagrama} pontos)")
    print(f"Ensemble por ponto: {NUM_SIMULACOES} rodadas de {STEPS} passos")
    print("=" * 60)
    
    for idx, mut in enumerate(LISTA_MUTACOES, 1):
        NOME_PASTA = f"Experimento_Diagrama_Fase_Mut_{mut:.3f}"
        CAMINHO_SIMULACAO = os.path.join(BASE_DIR, NOME_PASTA)
        os.makedirs(os.path.join(CAMINHO_SIMULACAO, 'data'), exist_ok=True)
        
        print(f"\n>>> [DIAGRAMA {idx}/{total_diagramas}] Processando Mutação: {mut*100:.2f}%...")
        
        matriz_fase = np.zeros((RES_B, RES_P))
        
        for i, b in enumerate(B_VALS):
            for j, p in enumerate(P_VALS):
                fc_medio = simular_cenario(b, p, mut)
                matriz_fase[i, j] = fc_medio
                
            progresso = ((i + 1) / RES_B) * 100
            print(f"  [{progresso:05.1f}%] Concluída linha b = {b:.3f}")
            
        # ==========================================
        # 5. SALVAMENTO DOS DADOS DA FATIA
        # ==========================================
        caminho_dados_npy = os.path.join(CAMINHO_SIMULACAO, 'data', 'matriz_fase.npy')
        np.save(caminho_dados_npy, matriz_fase)
        
        # ==========================================
        # 6. GERAÇÃO DO MAPA DE CALOR DISCRETO
        # ==========================================
        fig, ax = plt.subplots(figsize=(10, 8))
        
        niveis = np.arange(0.0, 1.01, 0.01) 
        cmap_base = plt.get_cmap('magma')
        norma_discreta = mcolors.BoundaryNorm(niveis, ncolors=cmap_base.N, clip=True)
        
        mapa = ax.imshow(matriz_fase, origin='lower', aspect='auto', 
                         cmap=cmap_base, norm=norma_discreta,
                         extent=[P_VALS[0], P_VALS[-1], B_VALS[0], B_VALS[-1]])
        
        ticks_rotulos = np.arange(0.0, 1.1, 0.10) 
        cbar = fig.colorbar(mapa, ax=ax, ticks=ticks_rotulos)
        cbar.ax.set_yticklabels([f"{t*100:.0f}%" for t in ticks_rotulos])
        cbar.set_label(r"Fração de Cooperadores $\langle F_c \rangle$", rotation=270, labelpad=20, fontsize=12)
        
        ax.axhline(1.60, color='red', linestyle='--', linewidth=1, alpha=0.7, label='Nowak $b_c$ Inferior (1.60)')
        ax.axhline(1.66, color='red', linestyle='-.', linewidth=1, alpha=0.7, label='Nowak $b_c$ Superior (1.66)')
        ax.axvline(0.407, color='cyan', linestyle='--', linewidth=1.5, alpha=0.7, label='Limiar Percolação ($p_c$)')
        
        ax.set_title(f"Diagrama de Fases (b, p) - Mutação: {mut*100:.2f}%", fontweight='bold', fontsize=14, pad=15)
        ax.set_xlabel("Porosidade do Meio ($p$)", fontsize=12)
        ax.set_ylabel("Tentação à Deserção ($b$)", fontsize=12)
        ax.legend(loc='lower left', framealpha=0.8)
        
        caminho_grafico = os.path.join(CAMINHO_SIMULACAO, 'diagrama_fases_discreto.png')
        plt.savefig(caminho_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✔ Diagrama para Mutação {mut*100:.2f}% concluído e salvo com sucesso!")

    print("\n" + "=" * 60)
    print("TODOS OS DIAGRAMAS FORAM CONCLUÍDOS COM SUCESSO. BOM DIA!")
    print("=" * 60)

if __name__ == "__main__":
    main()