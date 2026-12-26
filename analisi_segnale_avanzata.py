"""Bioacustica: elaborazioni esplorative, non identificazione biologica."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft, hilbert, welch, correlate, correlation_lags

def _mono(x):
    return np.mean(x,axis=1) if x.ndim==2 else x

def _hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def spectral_denoise(source,destination,noise_start_s=0,noise_end_s=0.5,attenuation=1.,block_s=8):
    """Sottrazione spettrale con rumore di riferimento selezionato; blocchi con contesto."""
    source=Path(source).expanduser().resolve(strict=True);destination=Path(destination).expanduser().absolute()
    if source==destination or attenuation<0 or attenuation>2 or block_s<=0:raise ValueError('Parametri non validi')
    with sf.SoundFile(source) as inp:
        fs=inp.samplerate;n=len(inp); channels=inp.channels
        a=int(noise_start_s*fs);b=int(noise_end_s*fs)
        if not 0<=a<b<=n or b-a<64:raise ValueError('Intervallo di solo rumore non valido')
        inp.seek(a);noise=inp.read(b-a,always_2d=True,dtype='float64')
        nfft=min(1024,max(64,2**int(np.floor(np.log2(len(noise))))));hop=nfft//4
        spectra=[]
        for ch in range(channels):
            _,_,z=stft(noise[:,ch],fs,nperseg=nfft,noverlap=nfft-hop)
            spectra.append(np.median(np.abs(z),axis=1))
        context=nfft*2;block=max(nfft*4,int(block_s*fs))
        destination.parent.mkdir(parents=True,exist_ok=True)
        with sf.SoundFile(destination,'w',samplerate=fs,channels=channels,subtype='FLOAT') as out:
            for start in range(0,n,block):
                end=min(n,start+block);left=max(0,start-context);right=min(n,end+context)
                inp.seek(left);x=inp.read(right-left,always_2d=True,dtype='float64')
                processed=np.empty_like(x)
                for ch in range(channels):
                    _,_,z=stft(x[:,ch],fs,nperseg=nfft,noverlap=nfft-hop)
                    magnitude=np.abs(z);target=np.maximum(magnitude-attenuation*spectra[ch][:,None],0)
                    _,y=istft(z*target/(magnitude+1e-15),fs,nperseg=nfft,noverlap=nfft-hop)
                    processed[:,ch]=y[:len(x)]
                out.write(processed[start-left:end-left])
    meta={'method':'spectral_subtraction_reference_noise','original':str(source),'original_sha256':_hash(source),'output_sha256':_hash(destination),'noise_interval_s':[noise_start_s,noise_end_s],'attenuation':attenuation,'block_s':block_s,'warning':'L intervallo di riferimento deve contenere solo rumore; possibili artefatti e perdita di vocalizzazioni'}
    destination.with_suffix('.provenienza.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    return meta

def envelope_modulation(source,out_dir,block_s=10):
    source=Path(source);out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with sf.SoundFile(source) as f:
        fs=f.samplerate;offset=0
        for block in f.blocks(blocksize=max(256,int(block_s*fs)),always_2d=True,dtype='float64'):
            y=_mono(block);envelope=np.abs(hilbert(y));smooth=np.convolve(envelope,np.ones(max(1,int(fs*.01)))/max(1,int(fs*.01)),mode='same')
            freq,p=welch(smooth-np.mean(smooth),fs,nperseg=min(len(y),max(256,int(fs*2))))
            valid=(freq>=.2)&(freq<=min(100,fs/2))
            modulation=float(freq[valid][np.argmax(p[valid])]) if np.any(valid) and np.max(p[valid])>1e-15 else None
            rows.append({'start_s':offset/fs,'duration_s':len(y)/fs,'envelope_mean':float(np.mean(envelope)),'envelope_max':float(np.max(envelope)),'modulation_peak_hz':modulation})
            offset+=len(y)
    if not rows:raise ValueError('Audio vuoto')
    with (out/'inviluppo_modulazione.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    (out/'inviluppo_modulazione_accessibile.txt').write_text('Analisi esplorativa per blocchi, la modulazione non identifica vocalizzazioni.\n'+'\n'.join(str(r) for r in rows),encoding='utf-8')
    return rows

def wavelet_multiresolution(source,out_dir,frequencies=(20,50,100,200,500,1000),max_seconds=30,backend='auto'):
    """Energie Morlet qualitative, in blocchi; backend PyWavelets o SciPy FFT.

    Nel fallback SciPy l'onda Morlet e costruita esplicitamente e convoluta
    con FFT: la normalizzazione differisce da PyWavelets, quindi NON confrontare
    direttamente energie fra backend. Non attribuire le bande a specie.
    """
    from scipy.signal import resample_poly,fftconvolve
    from math import gcd
    if backend not in {'auto','pywt','scipy_fft'}:raise ValueError('backend non valido')
    frequencies=np.asarray(frequencies,dtype=float)
    if frequencies.ndim!=1 or len(frequencies)==0 or not np.all(np.isfinite(frequencies)):
        raise ValueError('Frequenze non valide')
    if max_seconds<=0:raise ValueError('Durata massima non valida')
    source=Path(source).expanduser().resolve(strict=True)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    with sf.SoundFile(source) as f:
        fs=f.samplerate
        if np.any(frequencies<=0) or np.any(frequencies>=fs/2):raise ValueError('Frequenze fuori banda Nyquist')
        x=_mono(f.read(min(len(f),int(max_seconds*fs)),always_2d=True,dtype='float64'))
    if len(x)<32:raise ValueError('Audio insufficiente')
    original_fs=fs
    target=min(fs,max(2000,int(6*frequencies.max())))
    if target<fs:
        g=gcd(target,fs);x=resample_poly(x,target//g,fs//g);fs=target
    # Avoid overlarge 1 Hz scalograms: support of Morlet is ~8 sigma.
    if np.min(frequencies)<max(3.,8./(len(x)/fs)):
        raise ValueError('Durata troppo breve per le frequenze wavelet piu basse; servono piu cicli')
    pywt=None
    if backend in ('auto','pywt'):
        try:import pywt
        except ImportError:
            if backend=='pywt':raise RuntimeError('PyWavelets non disponibile; installa python -m pip install PyWavelets')
    if pywt is not None:
        used='pywt_morl';scales=pywt.central_frequency('morl')*fs/frequencies
        coeff,_=pywt.cwt(x,scales,'morl',sampling_period=1/fs,method='fft')
        power=abs(coeff)**2
    else:
        used='scipy_fft_morlet_6';powers=[]
        for freq in frequencies:
            # complex Morlet, zero mean, unit L2 energy; exploratory units.
            sigma=6/(2*np.pi*freq)
            half=max(3,int(np.ceil(4*sigma*fs)))
            t=np.arange(-half,half+1)/fs
            wave=np.exp(2j*np.pi*freq*t)*np.exp(-.5*(t/sigma)**2)
            wave-=np.mean(wave)
            wave/=np.sqrt(np.sum(abs(wave)**2))
            result=fftconvolve(x,np.conj(wave[::-1]),mode='same')
            powers.append(abs(result)**2)
        power=np.asarray(powers)
    chunk=max(256,int(fs*2))
    rows=[]
    for start in range(0,len(x),chunk):
        end=min(len(x),start+chunk)
        if end-start<32:continue
        rows.append({'start_s':start/fs,'durata_s':(end-start)/fs,
            **{f'energia_{f:g}_hz':float(np.mean(power[i,start:end])) for i,f in enumerate(frequencies)}})
    with (out/'wavelet_energie.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    meta={'backend':used,'fs_originale':original_fs,'fs_analisi':fs,'frequenze_hz':frequencies.tolist(),
          'file_origine_sha256':_hash(source),
          'avvertenza':'Energie relative e qualitative; livelli non calibrati, backend non equivalenti.'}
    (out/'wavelet_metadati.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'wavelet_accessibile.txt').write_text('Wavelet Morlet: metodo '+used+'. Energie relative per blocchi; NON classificazione biologica.\n'+
        '\n'.join(str(r) for r in rows)+'\n'+meta['avvertenza']+'\n',encoding='utf-8')
    return rows

def cross_correlation(source_a,source_b,out_dir,max_seconds=30):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    with sf.SoundFile(source_a) as fa,sf.SoundFile(source_b) as fb:
        if fa.samplerate!=fb.samplerate:raise ValueError('Campionamenti diversi: ricampionare prima con tracciabilità')
        fs=fa.samplerate;a=_mono(fa.read(min(len(fa),int(fs*max_seconds)),always_2d=True));b=_mono(fb.read(min(len(fb),int(fs*max_seconds)),always_2d=True))
    if len(a)<32 or len(b)<32:raise ValueError('Registrazioni troppo brevi')
    a=a-a.mean();b=b-b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
    if den<1e-12:raise ValueError('Segnale silenzioso')
    corr=correlate(a,b,mode='full',method='fft')/den
    lag=correlation_lags(len(a),len(b),mode='full')[np.argmax(abs(corr))]
    result={'lag_s':float(lag/fs),'correlation_signed':float(corr[np.argmax(abs(corr))]),'absolute_correlation':float(np.max(abs(corr))),'warning':'Correlazione su finestre selezionate; non dimostra stessa specie o richiamo'}
    (out/'correlazione_accessibile.txt').write_text('\n'.join(f'{k}: {v}' for k,v in result.items()),encoding='utf-8')
    (out/'correlazione.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
