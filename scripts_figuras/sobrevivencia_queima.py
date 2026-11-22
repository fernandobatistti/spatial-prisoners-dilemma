"""Sobrevivência da queima no limiar (Apêndice A.8.3).

Gera N_REDES = 4000 redes 801x801 de Moore em p = p_c com o sítio central ocupado, mede a
extensão química ell_max do aglomerado central (aglomerados que tocam a borda contam como
sobreviventes) e imprime a fração com ell_max >= t e as inclinações locais em escala
log-log, comparadas com delta = beta/(nu d_min).

    python sobrevivencia_queima.py           # as 4000 redes (cerca de uma hora)
    python sobrevivencia_queima.py --teste   # 40 redes, só para conferir que roda

Grava o que imprime em resultados_verificacao/sobrevivencia_queima.txt (com --teste,
sobrevivencia_queima_teste.txt) e mostra o progresso a cada 250 redes.
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
FIGURAS = os.path.join(AQUI, '..', 'figuras')
os.makedirs(FIGURAS, exist_ok=True)
sys.path.insert(0, AQUI)
import numpy as np, time
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.ndimage import label
rng=np.random.default_rng(11)
MOORE=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
L=801; c=L//2; S8=np.ones((3,3)); T=[1,2,4,8,16,32,64,128,256]
N_REDES=40 if '--teste' in sys.argv else 4000
SAIDA=os.path.join(AQUI,'resultados_verificacao'); os.makedirs(SAIDA,exist_ok=True)
linhas=[]
def out(*a):
    txt=' '.join(str(x) for x in a); print(txt, flush=True); linhas.append(txt)
vivos=np.zeros(len(T)); n=0; t0=time.time()
while n<N_REDES:
    occ=rng.random((L,L))>=0.592746; occ[c,c]=True
    lab,_=label(occ,structure=S8); cl=lab==lab[c,c]
    ys,xs=np.where(cl)
    if len(ys)==1: lmax=0
    else:
        idx=-np.ones((L,L),int); idx[ys,xs]=np.arange(len(ys)); rows=[];cols=[]
        for dr,dc in MOORE:
            r2=ys+dr;c2=xs+dc; ok=(r2>=0)&(r2<L)&(c2>=0)&(c2<L); ok[ok]=cl[r2[ok],c2[ok]]
            rows.append(idx[ys[ok],xs[ok]]); cols.append(idx[r2[ok],c2[ok]])
        A=coo_matrix((np.ones(sum(map(len,rows))),(np.concatenate(rows),np.concatenate(cols))),shape=(len(ys),)*2).tocsr()
        d=shortest_path(A,unweighted=True,indices=idx[c,c],directed=False); lmax=d.max()
        if len(ys)>0 and (ys.min()==0 or xs.min()==0 or ys.max()==L-1 or xs.max()==L-1): lmax=np.inf  # atingiu a borda
    vivos+=np.array([lmax>=t for t in T]); n+=1
    if n%250==0: print(f'  {n}/{N_REDES} redes ({time.time()-t0:.0f} s)', flush=True)
P=vivos/n
out('realizações:',n,' tempo %.0f s'%(time.time()-t0))
for t,p in zip(T,P): out(t, round(p,4))
m=np.array(T)>=8
out('delta ajustado (t>=8):', round(-np.polyfit(np.log(np.array(T)[m]),np.log(P[m]),1)[0],4), '| previsão beta/(nu d_min) =', round((5/48)/1.1307,4))

lt=np.log(np.array(T,float)); lP=np.log(P)
out('inclinações locais:', ', '.join(f'{T[i]}-{T[i+1]}: {-(lP[i+1]-lP[i])/(lt[i+1]-lt[i]):.3f}' for i in range(len(T)-1)))

nome='sobrevivencia_queima'+('_teste' if '--teste' in sys.argv else '')+'.txt'
with open(os.path.join(SAIDA,nome),'w',encoding='utf-8') as f: f.write('\n'.join(linhas)+'\n')
print('  ->', os.path.join(SAIDA,nome))
