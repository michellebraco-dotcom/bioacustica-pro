#!/usr/bin/env python3
"""Elaborazione conservativa, qualità per blocchi e metadati riproducibili."""
from pathlib import Path
import csv, json, hashlib, sys
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, iirnotch, filtfilt, welch, hilbert

def process(source, destination, kind='none', low=None, high=None, order=4, block_s=20):
    source=Path(source).expanduser().resolve(strict=True)
    destination=Path(destination).expanduser()
    if source==destination.resolve(): raise ValueError('Non sovrascrivere la registrazione originale')
    if not (1<=order<=10 and block_s>0): raise ValueError('Parametri non validi')
    with sf.SoundFile(source) as inp:
        fs=inp.samplerate; nyq=fs/2
        if kind in ('lowpass','highpass','notch'):
            if low is None or not 0<float(low)<nyq: raise ValueError('Frequenza fuori banda')
        if kind=='bandpass' and not (low is not None and high is not None and 0<float(low)<float(high)<nyq):
            raise ValueError('Banda non valida')
        if kind=='none': sos=None
        elif kind=='notch':
            from scipy.signal import tf2sos
            b,a=iirnotch(float(low),30,fs); sos=tf2sos(b,a)
        elif kind in ('lowpass','highpass','bandpass'):
            cutoff=[float(low),float(high)] if kind=='bandpass' else float(low)
            sos=butter(order,cutoff,btype=kind.replace('pass',''),fs=fs,output='sos')
        else: raise ValueError('Filtro sconosciuto')
        destination.parent.mkdir(parents=True,exist_ok=True)
        # Filtro a stato continuo per blocchi, evita discontinuità ai confini.
        from scipy.signal import sosfilt_zi
        zi=None
        with sf.SoundFile(destination,mode='w',samplerate=fs,channels=inp.channels,subtype='FLOAT') as out:
            while True:
                x=inp.read(max(1,int(fs*block_s)),always_2d=True,dtype='float64')
                if not len(x):break
                if not np.isfinite(x).all():raise ValueError('Campioni non finiti')
                if sos is not None:
                    if zi is None:zi=np.repeat(sosfilt_zi(sos)[:,:,None],inp.channels,axis=2)*x[0][None,None,:]
                    x,zi=sosfilt(sos,x,axis=0,zi=zi)
                out.write(x)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    meta={'source':str(source),'output':str(destination),'original_sha256':sha(source),
          'processed_sha256':sha(destination),'filter':kind,'low_hz':low,'high_hz':high,
          'order':order,'sample_rate':fs,'channels':inp.channels,'algorithm':'scipy.signal.sosfilt streaming causal',
          'python':sys.version.split()[0],'numpy':np.__version__}
    destination.with_suffix('.provenienza.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    return destination

def quality(source,output,block_s=10):
    source=Path(source); output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[]
    with sf.SoundFile(source) as fh:
        fs=fh.samplerate
        while True:
            x=fh.read(max(1,int(block_s*fs)),always_2d=True,dtype='float64')
            if not len(x):break
            y=np.mean(x,axis=1)
            rms=float(np.sqrt(np.mean(y*y)))
            if len(y)>=64:
                f,p=welch(y,fs=fs,nperseg=min(len(y),4096))
                peak=float(f[np.argmax(p)])
                q=p/(p.sum()+1e-30)
                entropy=float(-np.sum(q*np.log2(q+1e-30))/np.log2(len(q)))
            else:peak=entropy=None
            rows.append({'start_s':round((len(rows)*block_s),4),'duration_s':len(y)/fs,
                         'rms_dbfs':20*np.log10(max(rms,1e-15)),'peak_hz':peak,
                         'spectral_entropy_normalized':entropy,
                         'clipping_fraction':float(np.mean(np.abs(x)>=.999)),
                         'snr_db':'non stimabile senza riferimento del rumore'})
    if not rows:raise ValueError('Audio vuoto')
    with (output/'qualita_blocchi.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    (output/'qualita_accessibile.txt').write_text('QUALITA AUDIO PER BLOCCHI\n'+'\n'.join(str(r) for r in rows)+'\nSNR non calcolato: serve una stima verificabile del rumore di fondo.\n',encoding='utf-8')
    return rows
