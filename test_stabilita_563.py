import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from strumenti_verifica_562 import wav,split,report
with tempfile.TemporaryDirectory() as d:
 p=Path(d); a=p/'audio.wav'; x=np.zeros((320000,2)); x[-100:,0]=1; x[-100:,1]=-1
 sf.write(a,x,8000,subtype='FLOAT'); r=wav(a)
 assert r['scansione_integrale'] and r['secondi_esaminati']==40
 assert r['per_canale'][0]['campioni_prossimi_al_clipping']==100
 assert r['correlazioni'][0]['correlazione'] < -.99
 c=p/'split.csv'; c.write_text('gruppo,split\na\n')
 try:split(c)
 except ValueError:pass
 else:raise AssertionError('CSV incompleto accettato')
 c.write_text('gruppo,split\na,train\na,test\n'); assert split(c)['gruppi_condivisi']
 report(r,p/'report.txt')
 try:report(r,p/'report.txt')
 except FileExistsError:pass
 else:raise AssertionError('Sovrascrittura')
print('5.6.3: audio integrale, CSV e rapporti OK')
