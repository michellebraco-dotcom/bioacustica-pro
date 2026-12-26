from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import json
import soundfile as sf
from analisi_segnale_avanzata import spectral_denoise,envelope_modulation,cross_correlation,wavelet_multiresolution

def main():
    with TemporaryDirectory() as td:
        root=Path(td);fs=4000;t=np.arange(fs*2)/fs
        rng=np.random.default_rng(4)
        x=.2*np.sin(2*np.pi*250*t)*(1+.5*np.sin(2*np.pi*4*t))+.02*rng.normal(size=len(t))
        sf.write(root/'a.wav',x,fs);sf.write(root/'b.wav',np.roll(x,80),fs)
        spectral_denoise(root/'a.wav',root/'clean.wav',0,.3,1)
        assert sf.info(root/'clean.wav').frames==len(x)
        assert (root/'clean.provenienza.json').exists()
        assert len(envelope_modulation(root/'a.wav',root/'env'))>0
        c=cross_correlation(root/'a.wav',root/'b.wav',root/'corr')
        assert abs(abs(c['lag_s'])-.02)<.002,c
        rows=wavelet_multiresolution(root/'a.wav',root/'wav',frequencies=(100,250,500))
        assert rows and (root/'wav'/'wavelet_metadati.json').exists()
        print('Wavelet eseguita con backend:',json.loads((root/'wav'/'wavelet_metadati.json').read_text())['backend'])
        try:spectral_denoise(root/'a.wav',root/'a.wav')
        except ValueError:pass
        else:raise AssertionError('Originale sovrascritto')
        print('4.8: test elaborazione e integrità superati')
if __name__=='__main__':main()
