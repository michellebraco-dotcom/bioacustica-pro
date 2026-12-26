"""24 segnali sintetici riproducibili; nessuna misura di accuratezza biologica."""
import numpy as np
from scipy.signal import butter,sosfilt
from laboratorio_bioacustica_pro import pitch_frames,summarize_pitch
rng=np.random.default_rng(20261102)
fs=8000;t=np.arange(fs*5)/fs
cases=[]
for freq in [15,30,80,190,350]:
    clean=sum(.2/k*np.sin(2*np.pi*freq*k*t) for k in range(1,5))
    cases += [(freq,clean),(freq,clean+rng.normal(0,.004,len(t))),
              (freq,clean+rng.normal(0,.025,len(t))),
              (freq,sum(.2/k*np.sin(2*np.pi*freq*k*t) for k in range(2,5)))]
cases += [(None,np.zeros_like(t)),(None,rng.normal(0,.05,len(t))),
          (None,sosfilt(butter(4,150,btype='low',fs=fs,output='sos'),rng.normal(0,.08,len(t))))]
clicks=np.zeros_like(t)
for k in rng.choice(np.arange(100,len(t)-100),size=120,replace=False):
    clicks[k:k+4]+=[.06,.15,-.10,-.02]
cases.append((None,clicks))
pass_tone=0; pass_negative=0
for freq,signal in cases:
    rows,_=pitch_frames(signal,fs,10,450,analysis_ms=1000,hop_ms=250,max_frames=18)
    out=summarize_pitch(rows)
    if freq is None:
        pass_negative+=out['status']=='non_determinabile'
    else:
        estimate=out.get('median_candidate_hz')
        pass_tone+=estimate is not None and abs(estimate-freq)<=max(2.,freq*.06)
assert pass_tone==20,(pass_tone,20)
assert pass_negative==4,(pass_negative,4)
print('BENCHMARK F0 5.5.2: 20/20 stime note entro tolleranza e 4/4 controlli negativi; SOLO sintetico')
