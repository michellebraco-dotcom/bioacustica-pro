import tempfile,numpy as np
from pathlib import Path
from esploratore_spettrogramma import load_matrix,describe,explore
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'matrice_spettrogramma.npz';np.savez_compressed(p,freq_hz=np.array([100.,200.,300.]),time_s=np.array([0.,1.,2.]),psd_fs2_per_hz=np.array([[1.,1.,1.],[2.,3.,2.],[1.,1.,1.]]))
 f,t,m=load_matrix(p);assert '200.00 Hz' in describe(f,t,m,1,100,300)
 commands=iter(['t 1.1','v 200','b 100 250','n','p','g 100 200','q']);results=[]
 explore(p,input_fn=lambda prompt:next(commands),output=results.append)
 assert any('1.0000' in r for r in results) and any('PSD' in r for r in results)
print('5.1 ESPLORAZIONE ACCESSIBILE: TEST SUPERATO')
