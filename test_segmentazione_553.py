"""Regressioni sintetiche con verita temporale nota, NON validazione biologica."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from segmentazione_robusta_553 import robust_energy_events,matches,check_audio_segmentation,write_assessment
from laboratorio_bioacustica_pro import spectrogram,frame_features,detect_events,match_annotated_events
from analisi_segnale_avanzata import wavelet_multiresolution

fs=8000
rng=np.random.default_rng(2026)
x=rng.normal(0,.005,fs*12)
ref=[]
for k,(start,dur) in enumerate([(1.2,.18),(2.75,.3),(4.15,.13),(6.7,.2),(9.35,.42)]):
 a=round(start*fs);b=round((start+dur)*fs);tt=np.arange(b-a)/fs
 x[a:b]+=.21*np.sin(2*np.pi*(120+40*k)*tt)*np.sin(np.pi*np.arange(len(tt))/len(tt))**2
 ref.append((start,start+dur))

def score(y,rate,offset=0):
 ev=robust_energy_events(y,rate)
 intervals=[(max(0,a-offset),b-offset) for a,b,_ in ev if b>offset]
 match,missing,extra=matches(ref,intervals,.25)
 return len(match),len(missing),len(extra)

assert score(x,fs)==(5,0,0),score(x,fs)
assert score(.5*x,fs)==(5,0,0)
assert score(resample_poly(x,2,1),fs*2)==(5,0,0)
assert score(np.r_[np.zeros(fs//4),x],fs,.25)==(5,0,0)
noise=x+rng.normal(0,np.sqrt(np.mean(x*x))*10**(-25/20),len(x))
assert score(noise,fs)[0]>=4,score(noise,fs)

f,t,p=spectrogram(x,fs,40,10)
legacy=detect_events(t,frame_features(f,t,p)['energy_db'])
report=check_audio_segmentation(x,fs,legacy)
assert len(report['per_evento'])==len(legacy)
assert len(report['test'])==4
assert all(0<=r['indice_concordanza_metodi_e_perturbazioni']<=1 for r in report['per_evento'])
assert match_annotated_events(ref,[(a,b) for a,b,_ in robust_energy_events(x,fs)])['tp']==5
with TemporaryDirectory() as tmp:
 out=Path(tmp)
 write_assessment(out,report)
 assert (out/'stabilita_segmentazione.json').exists()
 sf.write(out/'known.wav',.35*np.sin(2*np.pi*250*np.arange(2*fs)/fs),fs)
 rows=wavelet_multiresolution(out/'known.wav',out/'wavelet',frequencies=(100,250,500),backend='scipy_fft')
 assert rows
 meta=json.loads((out/'wavelet'/'wavelet_metadati.json').read_text())
 assert meta['backend']=='scipy_fft_morlet_6'
 # La banda vicina ai 250 Hz deve rispondere piu fortemente di 100 e 500 Hz.
 assert rows[0]['energia_250_hz']>rows[0]['energia_100_hz']*2
 assert rows[0]['energia_250_hz']>rows[0]['energia_500_hz']*2
 print('TEST 5.5.3 PASS: 5/5 eventi sintetici, ricampionamento, shift, rumore, wavelet con SciPy')
