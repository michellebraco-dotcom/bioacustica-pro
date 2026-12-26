import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scientifico_566 import candidati_audio
from strumenti_verifica_562 import report
from rapporto_unificato import create
with tempfile.TemporaryDirectory() as d:
 p=Path(d); t=np.arange(96000*3)/96000; z=np.zeros_like(t); x=np.sin(2*np.pi*24000*t)
 for name,y in [('a',x),('b',x*.4),('c',np.sin(2*np.pi*12000*t))]: sf.write(p/(name+'.wav'),np.column_stack([z,y]),96000,subtype='FLOAT')
 r=candidati_audio(p); assert [(x['file_a'],x['file_b']) for x in r['candidati']]==[('a.wav','b.wav')],r
 report({'risultato':'MARCATORE_TEST_568'},p/'Controlli_scientifici'/'test.txt'); create(p)
 assert 'MARCATORE_TEST_568' in (p/'rapporto_scientifico_unificato_accessibile.txt').read_text()
print('Multicanale 24 kHz e rapporto unificato OK')
