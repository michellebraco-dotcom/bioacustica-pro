import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from controllo_audio_561 import analizza
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'test.wav'
    t=np.arange(16000)/16000
    x=np.stack([.5*np.sin(2*np.pi*100*t),-.5*np.sin(2*np.pi*100*t)],axis=1)
    sf.write(p,x,16000,subtype='FLOAT')
    r=analizza(p)
    assert r['canali']==2 and r['banda_disponibile_hz']==8000
    assert r['banda_completa'] is False
    assert r['correlazioni'][0]['correlazione'] < -.99
    assert all(not c['silenzio_probabile'] for c in r['per_canale'])
    assert r['secondi_esaminati']==1
print('TEST AUDIO 5.6.1: OK')
