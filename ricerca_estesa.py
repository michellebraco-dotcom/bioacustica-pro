"""Funzioni sperimentali di ricerca. Non equivalgono a validazione metrologica."""
from __future__ import annotations
import csv,json,sqlite3,time,hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal,optimize

STATUS={
 'LTSA numerica a frequenze complete':'IMPLEMENTATA / NON VALIDATA SUL CAMPO',
 'Localizzazione multicanale 2D/3D':'SPERIMENTALE / RICHIEDE GEOMETRIA E SINCRONIA',
 'Registrazione continua a segmenti':'SPERIMENTALE / RICHIEDE DISPOSITIVO AUDIO',
 'Revisione collaborativa annotazioni':'IMPLEMENTATA OFFLINE / NON COLLABORAZIONE REMOTA',
 'Bande 1/3 ottava e calibrazione':'SPERIMENTALE / NON CERTIFICATA',
 'Validazione probabilita ML':'IMPLEMENTATA / DATI INDIPENDENTI A CARICO DEL RICERCATORE',
 'Collaborazione remota simultanea':'NON IMPLEMENTATA',
 'Localizzazione 3D senza geometria idrofoni':'NON POSSIBILE'}

def ltsa(audio,output,window_seconds=60,nfft=2048):
    """PSD media Welch in blocchi consecutivi, output CSV a risoluzione di bin FFT."""
    if window_seconds<=0 or nfft<64 or nfft>16384:raise ValueError('Parametri LTSA non validi')
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    with sf.SoundFile(audio) as f:
        fs=f.samplerate;size=max(nfft,int(window_seconds*fs));freqs=np.fft.rfftfreq(nfft,1/fs)
        with (out/'ltsa_spettro.csv').open('w',encoding='utf-8',newline='') as stream:
            w=csv.writer(stream);w.writerow(['inizio_s','fine_s']+[f'{v:.4f}_Hz' for v in freqs]);start=0;count=0
            while True:
                x=f.read(size,always_2d=True,dtype='float64')
                if not len(x):break
                mono=x.mean(axis=1)
                if len(mono)<nfft:mono=np.pad(mono,(0,nfft-len(mono)))
                _,psd=signal.welch(mono,fs=fs,nperseg=nfft,noverlap=nfft//2)
                w.writerow([start/fs,(start+len(x))/fs]+[float(v) for v in psd]);start+=len(x);count+=1
    (out/'ltsa_metadati.json').write_text(json.dumps({'fonte':str(Path(audio).resolve()),'frequenze_hz':len(freqs),'finestre':count,'nfft':nfft,'campionamento_hz':fs,'unita':'PSD digitale^2/Hz, NON SPL','stato':STATUS['LTSA numerica a frequenze complete']},ensure_ascii=False,indent=2),encoding='utf-8')
    return out/'ltsa_spettro.csv'

def locate_array(audio,geometry_json,output,speed=1500,dimension=2,max_seconds=30):
    """GCC-PHAT + least squares TDOA; modello campo lontano, stima direzione non distanza."""
    if dimension not in (2,3) or speed<=0:raise ValueError('Dimensione o velocita non valida')
    geom=np.asarray(json.loads(Path(geometry_json).read_text(encoding='utf-8'))['positions_m'],dtype=float)
    if geom.ndim!=2 or geom.shape[1]!=dimension or len(geom)<dimension+1 or not np.isfinite(geom).all():raise ValueError('Geometria incompleta')
    if np.linalg.matrix_rank(geom[1:]-geom[0])<dimension:raise ValueError('Geometria degenerata: impossibile localizzare')
    with sf.SoundFile(audio) as f:
        if f.channels!=len(geom):raise ValueError('Canali audio diversi dagli idrofoni')
        fs=f.samplerate;x=f.read(min(f.frames,int(max_seconds*fs)),always_2d=True)
    if len(x)<32:raise ValueError('Audio insufficiente')
    ref=x[:,0]-np.mean(x[:,0]);delays=[];scores=[]
    for j in range(1,len(geom)):
        y=x[:,j]-np.mean(x[:,j]);n=1<<int(np.ceil(np.log2(2*len(ref)-1)))
        cross=np.fft.rfft(ref,n)*np.conj(np.fft.rfft(y,n));cross/=np.maximum(np.abs(cross),1e-12)
        cc=np.fft.irfft(cross,n);limit=min(n//2,int(np.ceil(np.linalg.norm(geom[j]-geom[0])/speed*fs))+1)
        segment=np.r_[cc[-limit:],cc[:limit+1]];lag=np.argmax(np.abs(segment))-limit
        delays.append(lag/fs);scores.append(float(np.max(np.abs(segment))))
    baselines=geom[1:]-geom[0];b=np.asarray(delays)*speed
    # Solve far-field unit direction. Sign convention depends on channel ordering.
    raw=np.linalg.lstsq(baselines,b,rcond=None)[0];norm=np.linalg.norm(raw)
    if norm<1e-9:raise ValueError('Ritardi nulli o segnale non informativo')
    direction=raw/norm;residual=float(np.linalg.norm(baselines@direction-b))
    result={'direction_unit_vector':direction.tolist(),'dimension':dimension,'delays_seconds':delays,'residual_m':residual,'peak_scores':scores,'geometry_m':geom.tolist(),'model':'campo lontano, direzione soltanto; non posizione/distanza','warning':'SPERIMENTALE: sincronia, riflessioni, ambiguita e orientamento assi non verificati; non usare per decisioni operative'}
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');return result

def review_annotations(db,output,overlap_threshold=.5):
    """Confronto etichette di annotatori differenti su audio e intervalli sovrapposti."""
    if not 0<=overlap_threshold<=1:raise ValueError('Soglia non valida')
    con=sqlite3.connect(db)
    try:rows=con.execute('SELECT audio,start,end,label,annotator FROM annotations ORDER BY audio,start').fetchall()
    finally:con.close()
    results=[]
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if a[0]!=b[0] or a[4]==b[4]:continue
            intersection=max(0,min(a[2],b[2])-max(a[1],b[1]));union=max(a[2],b[2])-min(a[1],b[1]);iou=intersection/union if union else 0
            if iou>=overlap_threshold:results.append({'audio':a[0],'annotatori':[a[4],b[4]],'etichette':[a[3],b[3]],'iou':iou,'concordi':a[3]==b[3]})
    Path(output).write_text(json.dumps({'coppie':results,'nota':'Il matching per sovrapposizione non sostituisce un protocollo di annotazione con ground truth; coppie non corrispondenti non incluse'},ensure_ascii=False,indent=2),encoding='utf-8')
    return len(results)

def third_octave(audio,output,pa_per_unit=None,seconds=10):
    """Livelli 1/3 ottava digitali o riferiti a 1 uPa con fattore calibrato; filtri Butterworth."""
    if seconds<=0 or (pa_per_unit is not None and pa_per_unit<=0):raise ValueError('Parametri non validi')
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    with sf.SoundFile(audio) as f:
        fs=f.samplerate;centers=1000*2**(np.arange(-24,24)/3);centers=centers[(centers/2**(1/6)>10)&(centers*2**(1/6)<fs*.48)]
        filters=[signal.butter(4,[c/2**(1/6),c*2**(1/6)],btype='bandpass',fs=fs,output='sos') for c in centers]
        with out.open('w',newline='',encoding='utf-8') as h:
            w=csv.writer(h);w.writerow(['inizio_s','fine_s']+[f'{c:.2f}_Hz' for c in centers]);start=0
            while True:
                x=f.read(int(fs*seconds),always_2d=True,dtype='float64')
                if not len(x):break
                mono=x.mean(axis=1);vals=[]
                for sos in filters:
                    filtered=signal.sosfilt(sos,mono);rms=float(np.sqrt(np.mean(filtered**2)))
                    vals.append(20*np.log10(max(rms*(pa_per_unit or 1)/(1e-6 if pa_per_unit else 1),1e-30)))
                w.writerow([start/fs,(start+len(x))/fs]+vals);start+=len(x)
    return out

def validate_probabilities(csv_path,output):
    """Binary classification truth (0/1), probability (0..1)."""
    from sklearn.metrics import brier_score_loss,roc_auc_score,average_precision_score
    with open(csv_path,encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Dataset vuoto')
    truth=np.array([int(r['truth']) for r in rows]);p=np.array([float(r['probability']) for r in rows])
    if not np.isin(truth,[0,1]).all() or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Valori invalidi')
    result={'n':len(rows),'brier':float(brier_score_loss(truth,p)),'average_precision':float(average_precision_score(truth,p)) if len(set(truth))==2 else None,'roc_auc':float(roc_auc_score(truth,p)) if len(set(truth))==2 else None,'note':'Validita dipende dall indipendenza e rappresentativita del dataset'}
    Path(output).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8');return result

def record_segments(folder,segment_seconds=60,total_seconds=600,samplerate=16000,channels=1):
    """Acquisizione locale a segmenti, con manifest e SHA. Non servizio di background."""
    if not (1<=segment_seconds<=3600 and 1<=total_seconds<=86400 and 8000<=samplerate<=192000 and 1<=channels<=16):raise ValueError('Parametri non validi')
    try:import sounddevice as sd
    except ImportError as e:raise RuntimeError('Installare sounddevice nel venv') from e
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);manifest=folder/'manifest_registrazione.jsonl';done=0
    while done<total_seconds:
        duration=min(segment_seconds,total_seconds-done);stamp=time.strftime('%Y%m%d_%H%M%S');target=folder/f'reg_{stamp}_{done:07d}.wav'
        # Stream to disk, avoid accumulating long recordings in RAM.
        with sf.SoundFile(target,mode='x',samplerate=samplerate,channels=channels,subtype='PCM_24') as sink:
            with sd.InputStream(samplerate=samplerate,channels=channels,dtype='float32') as stream:
                remain=int(duration*samplerate)
                while remain:
                    block,overflow=stream.read(min(remain,4096))
                    if overflow:print('AVVISO: overflow ingresso, segmento da verificare')
                    sink.write(block);remain-=len(block)
        digest=hashlib.sha256(target.read_bytes()).hexdigest()
        with manifest.open('a',encoding='utf-8') as f:f.write(json.dumps({'file':target.name,'sha256':digest,'seconds':duration,'status':'registrato_non_validato'})+'\n')
        done+=duration
    return manifest

def menu():
    while True:
        print('\nRICERCA ESTESA 5.0 - STATI DI AFFIDABILITA')
        for i,(k,v) in enumerate(STATUS.items(),1):print(f'{i}. {k}: {v}')
        print('A LTSA completa numerica; B direzione multicanale; C revisione annotazioni; D terzi ottava; E probabilita ML; F registrazione segmentata; 0 indietro')
        choice=input('Scelta: ').strip().upper()
        if choice=='0':return
        try:
            if choice=='A':print(ltsa(input('Audio: '),input('Cartella risultati: ')))
            elif choice=='B':print(locate_array(input('Audio multicanale: '),input('JSON geometria (positions_m): '),input('JSON risultati: '),float(input('Velocita m/s [1500]: ') or 1500),int(input('Dimensioni 2/3 [2]: ') or 2)))
            elif choice=='C':print('Coppie confrontate:',review_annotations(input('DB annotazioni: '),input('JSON risultato: ')))
            elif choice=='D':print(third_octave(input('Audio: '),input('CSV risultato: '),float(v) if (v:=input('Pa/unita digitale (vuoto non calibrato): ').strip()) else None))
            elif choice=='E':print(validate_probabilities(input('CSV truth,probability: '),input('JSON risultato: ')))
            elif choice=='F':print(record_segments(input('Cartella output: '),float(input('Secondi per segmento [60]: ') or 60),float(input('Secondi totali [600]: ') or 600)))
            else:print('Voce non valida')
        except Exception as e:print('Operazione non completata:',type(e).__name__,str(e))
