"""Controlli non distruttivi per WAV: metadati, qualità, bande e canali.
Nessuna identificazione biologica è implicata dai risultati.
"""
from __future__ import annotations
import argparse, json, math, pathlib, hashlib
import numpy as np
import soundfile as sf

def analizza(percorso, banda_massima_hz=15000, secondi_massimi=30):
    p=pathlib.Path(percorso)
    if not p.is_file() or p.is_symlink(): raise ValueError('File inesistente o collegamento simbolico')
    if p.suffix.lower() not in ('.wav','.wave'): raise ValueError('Sono supportati solo WAV')
    if not (math.isfinite(banda_massima_hz) and banda_massima_hz>0): raise ValueError('Banda non valida')
    if secondi_massimi is not None and not (math.isfinite(secondi_massimi) and secondi_massimi>0): raise ValueError('Durata campione non valida')
    with sf.SoundFile(p) as f:
        fs, channels, frames = f.samplerate, f.channels, len(f)
        if fs<=0 or channels<=0: raise ValueError('Metadati audio non validi')
        n=frames if secondi_massimi is None else min(frames,max(1,int(fs*secondi_massimi)))
        if not n: raise ValueError("Audio vuoto")
        if channels>64: raise ValueError("Troppi canali per audit")
        # Lettura in blocchi, senza caricare l'intero file.
        peak=np.zeros(channels); squares=np.zeros(channels); count=0; clipped=np.zeros(channels,dtype=np.int64)
        sums=np.zeros(channels); cross=np.zeros((channels,channels))
        while count<n:
            block=f.read(min(65536,n-count),dtype='float64',always_2d=True)
            if not len(block): break
            if not np.isfinite(block).all(): raise ValueError('Campioni audio non finiti')
            peak=np.maximum(peak,np.max(np.abs(block),axis=0))
            squares+=np.sum(block*block,axis=0)
            clipped+=np.sum(np.abs(block)>=0.999,axis=0)
            sums+=block.sum(axis=0)
            cross+=block.T@block
            count+=len(block)
    rms=np.sqrt(squares/max(count,1))
    cov=cross-np.outer(sums,sums)/max(count,1)
    correlations=[]
    if channels>1 and count>1:
        for i in range(channels):
            for j in range(i+1,channels):
                if cov[i,i]>1e-20 and cov[j,j]>1e-20:
                    correlations.append({'canali':[i+1,j+1],'correlazione':round(float(np.clip(cov[i,j]/np.sqrt(cov[i,i]*cov[j,j]),-1,1)),4)})
    nyquist=fs/2
    return {'file':p.name,'frequenza_campionamento_hz':fs,'canali':channels,'durata_totale_secondi':round(frames/fs,3),
            'scansione_integrale':count==frames,'secondi_esaminati':round(count/fs,3),'nyquist_hz':nyquist,
            'banda_richiesta_hz':banda_massima_hz,'banda_disponibile_hz':min(banda_massima_hz,nyquist),
            'banda_completa':nyquist>=banda_massima_hz,
            'nota_banda':'Le frequenze sopra Nyquist non sono misurabili, non sono assenti',
            'per_canale':[{'canale':i+1,'picco':round(float(peak[i]),6),'rms':round(float(rms[i]),6),
                           'campioni_prossimi_al_clipping':int(clipped[i]),'silenzio_probabile':bool(rms[i]<1e-5)} for i in range(channels)],
            'correlazioni':correlations,'nota':'Analisi descrittiva; non è una classificazione biologica né una calibrazione idrofonica'}

def main():
    parser=argparse.ArgumentParser(description='Controllo WAV accessibile e non distruttivo')
    parser.add_argument('wav'); parser.add_argument('--banda-hz',type=float,default=15000)
    parser.add_argument('--secondi',type=float,default=30)
    args=parser.parse_args()
    print(json.dumps(analizza(args.wav,args.banda_hz,args.secondi),ensure_ascii=False,indent=2))
if __name__=='__main__': main()
