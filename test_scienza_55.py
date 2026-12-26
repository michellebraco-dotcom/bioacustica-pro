from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.io import wavfile
from separazione_sperimentale_55 import decompose_wav
from assistente_scientifico_55 import advise
assert 'etichette' in advise('come riconoscere una specie?')
assert 'NMF' in advise('come separare vocalizzi sovrapposti?')
with TemporaryDirectory() as d:
    d=Path(d);fs=8000;t=np.arange(fs*2)/fs
    x=(.3*np.sin(2*np.pi*300*t)+.2*np.sin(2*np.pi*900*t))
    source=d/'input.wav';wavfile.write(source,fs,(x*32767).astype(np.int16))
    result=decompose_wav(source,d/'output',2,25)
    assert len(result['componenti'])==2
    for p in result['componenti']:
        rate, y=wavfile.read(p);assert rate==fs and len(y)==len(x)
    try: decompose_wav(source,d/'output',2,25)
    except FileExistsError: pass
    else: raise AssertionError('Sovrascrittura non bloccata')
print('TEST NUOVI STRUMENTI 5.5 SUPERATO')
