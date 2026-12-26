from pathlib import Path
import tempfile,csv
import numpy as np,soundfile as sf
import bioacustica_ml as ml
from rapporto_unificato import create
with tempfile.TemporaryDirectory() as d:
 p=Path(d); fs=5000;t=np.arange(fs)/fs
 sf.write(p/'a.wav',.3*np.sin(2*np.pi*200*t),fs)
 manifest=p/'input.csv'
 ml.write_csv(manifest,['path','start_s','end_s'],[{'path':str(p/'a.wav'),'start_s':a,'end_s':b} for a,b in [(0,.04),(.1,.19),(.2,.4)]])
 rows,issues=ml.index_audio(manifest,p/'caratteristiche_eventi.csv')
 exc=ml.read_csv(p/'caratteristiche_eventi.esclusioni.csv')
 assert len(rows)==2,(len(rows),issues)
 assert len(exc)==1 and exc[0]['input_row']=='1',exc
 assert '0.080' in exc[0]['reason']
 print('OK: 3 eventi, 2 caratteristiche, 1 esclusione motivata')
