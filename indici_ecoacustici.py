#!/usr/bin/env python3
"""Indici ecoacustici esplorativi, non stime di biodiversita o sorgenti biologiche.
ACI: somma delle variazioni assolute tra spettri consecutivi divisa per la somma
 delle ampiezze spettrali per bin, aggregata su blocchi indipendenti.
NDSI: (energia banda B - energia banda A)/(energia banda B + energia banda A).
Le bande A/B sono descrittive, NON assegnazioni automatiche antropofonia/biofonia.
"""
from pathlib import Path
import argparse, csv, json, math
import numpy as np
import soundfile as sf
from scipy.signal import stft

def calculate(audio, output, band_a, band_b, frame_ms=100, hop_ms=50, block_s=10, channel=1):
    audio=Path(audio).expanduser().resolve(strict=True)
    output=Path(output).expanduser()
    with sf.SoundFile(audio) as fh:
        fs=fh.samplerate
        if not 1<=channel<=fh.channels: raise ValueError('Canale non disponibile')
        nyq=fs/2
        bands=[tuple(map(float,b)) for b in (band_a,band_b)]
        for low,high in bands:
            if not (math.isfinite(low) and math.isfinite(high) and 0<=low<high<=nyq):
                raise ValueError(f'Banda non misurabile: {low}-{high} Hz; Nyquist {nyq} Hz')
        if not (5<=frame_ms<=2000 and 1<=hop_ms<=frame_ms and block_s>0):
            raise ValueError('Frame, hop o blocco non validi')
        nper=max(16,round(fs*frame_ms/1000)); hop=max(1,round(fs*hop_ms/1000))
        if nper>fs*block_s: raise ValueError('Il blocco deve contenere almeno un frame')
        rows=[]; index=0
        while True:
            x=fh.read(max(nper,int(round(block_s*fs))),dtype='float64',always_2d=True)
            if len(x)<nper:break
            y=x[:,channel-1]
            if not np.isfinite(y).all():raise ValueError('Audio contiene valori non finiti')
            f,t,z=stft(y,fs=fs,window='hann',nperseg=nper,noverlap=nper-hop,boundary=None,padded=False)
            amp=np.abs(z); power=amp**2
            masks=[(f>=lo)&(f<=hi) for lo,hi in bands]
            if not all(np.any(m) for m in masks):raise ValueError('Banda senza bin FFT: aumentare durata frame')
            energies=[float(np.sum(power[m,:])) for m in masks]
            denom=sum(energies)
            ndsi=(energies[1]-energies[0])/denom if denom>1e-24 else None
            # ACI: variazione temporale relativa per ciascun bin; non confondere con indice di specie.
            if amp.shape[1]<2:aci=None
            else:
                changes=np.sum(np.abs(np.diff(amp,axis=1)),axis=1)
                sums=np.sum(amp,axis=1)
                aci=float(np.sum(np.divide(changes,sums,out=np.zeros_like(changes),where=sums>1e-12)))
            # ADI/AEI: diversità/equità delle occupazioni di sottobande nella banda B.
            edges=np.linspace(bands[1][0],bands[1][1],11)
            occupancy=[]
            for lo,hi in zip(edges[:-1],edges[1:]):
                mask=(f>=lo)&(f<hi)
                occupancy.append(float(np.mean(power[mask,:]>1e-12)) if np.any(mask) else 0.)
            occup=np.asarray(occupancy)
            if occup.sum()>0:
                prob=occup/occup.sum()
                adi=float(-np.sum(prob[prob>0]*np.log(prob[prob>0])))
                sorted_occ=np.sort(occup)
                aei=float(np.sum((2*np.arange(1,len(occup)+1)-len(occup)-1)*sorted_occ)/(len(occup)*occup.sum()))
            else:adi=aei=None
            # BI esplorativo: integrale dello spettro medio in dB rispetto al minimo della banda.
            bandmask=masks[1]
            bandamp=np.mean(amp[bandmask,:],axis=1)
            db=20*np.log10(np.maximum(bandamp,1e-12))
            bi=float(np.trapezoid(np.maximum(db-np.min(db),0),f[bandmask])) if len(db)>1 else None
            rows.append({'adi':adi,'aei':aei,'bi_db_hz':bi,'blocco':index+1,'inizio_s':round(index*block_s,4),
                'durata_s':round(len(y)/fs,4),'aci':aci,'ndsi':ndsi,
                'energia_a':energies[0],'energia_b':energies[1]})
            index+=1
    if not rows:raise ValueError('Registrazione troppo breve per il frame scelto')
    output.mkdir(parents=True,exist_ok=True)
    dest=output/'indici_ecoacustici.csv'
    with dest.open('w',encoding='utf-8',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    info={'file':str(audio),'sample_rate_hz':fs,'canale':channel,'banda_a_hz':bands[0],
        'banda_b_hz':bands[1],'frame_ms':frame_ms,'hop_ms':hop_ms,'blocco_s':block_s,
        'adi_aei_bi_definizione':'ADI Shannon delle occupazioni di 10 sottobande B, AEI Gini delle occupazioni, BI area spettrale dB sopra minimo banda B; definizioni esplorative e dipendenti dalla soglia',
        'aci_definizione':'Somma per frequenza delle variazioni assolute tra frame / somma ampiezze nel blocco',
        'ndsi_definizione':'(energia B - energia A) / (energia B + energia A), su potenza STFT',
        'avvertenza':'Bande descrittive, non identificano sorgenti biologiche o antropiche; non indice validato di biodiversita'}
    (output/'parametri_ecoacustici.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    def summary(key):
        vals=[r[key] for r in rows if r[key] is not None]
        return f'{np.median(vals):.6f}' if vals else 'non determinabile'
    report=(f'INDICI ECOACUSTICI ESPLORATIVI\nRegistrazione: {audio.name}\n'
       f'Campionamento: {fs} Hz; Nyquist: {fs/2:g} Hz; canale: {channel}\n'
       f'Banda A: {bands[0][0]:g}-{bands[0][1]:g} Hz\nBanda B: {bands[1][0]:g}-{bands[1][1]:g} Hz\n'
       f'Frame: {frame_ms:g} ms; hop: {hop_ms:g} ms; blocco: {block_s:g} s\n'
       f'Blocchi: {len(rows)}; ACI mediano: {summary("aci")}; NDSI mediano: {summary("ndsi")}\n'
       f'ADI mediano: {summary("adi")}; AEI mediano: {summary("aei")}; BI mediano: {summary("bi_db_hz")}\n'
       'ACI: variazioni temporali relative delle ampiezze per bin spettrale.\n'
       'NDSI: differenza normalizzata fra energia delle due bande impostate.\n'
       'ATTENZIONE: questi indici dipendono da parametri, bande, rumore e calibrazione.\n'
       'Non identificano animali, numero di specie, biodiversita o sorgenti antropiche.\n'
       'Non confrontare valori ottenuti con impostazioni diverse.\n')
    (output/'rapporto_ecoacustico_accessibile.txt').write_text(report,encoding='utf-8')
    return output/'rapporto_ecoacustico_accessibile.txt'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('audio');p.add_argument('output')
    p.add_argument('--band-a',nargs=2,type=float,required=True,metavar=('MIN','MAX'))
    p.add_argument('--band-b',nargs=2,type=float,required=True,metavar=('MIN','MAX'))
    p.add_argument('--frame-ms',type=float,default=100)
    p.add_argument('--hop-ms',type=float,default=50)
    p.add_argument('--block-s',type=float,default=10)
    p.add_argument('--channel',type=int,default=1)
    args=p.parse_args()
    print(calculate(args.audio,args.output,args.band_a,args.band_b,args.frame_ms,args.hop_ms,args.block_s,args.channel))
if __name__=='__main__':main()
