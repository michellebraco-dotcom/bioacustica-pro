"""Strumenti di ricerca offline accessibili, senza modificare gli audio sorgenti.
Le stime assolute richiedono una calibrazione reale. Nessuna identificazione di specie automatica.
"""
from __future__ import annotations
import csv, hashlib, json, sqlite3, time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal


def _hash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def archive(db,folder):
    """Indice SQLite con hash, non sposta ne modifica gli audio."""
    db=Path(db);db.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(db)
    try:
        con.execute('CREATE TABLE IF NOT EXISTS recordings (path TEXT PRIMARY KEY, sha256 TEXT, seconds REAL, samplerate INTEGER, channels INTEGER, size INTEGER, indexed_at REAL)')
        count=0; errors=[]
        for p in sorted(Path(folder).rglob('*')):
            if p.suffix.lower() not in ('.wav','.flac','.ogg','.aif','.aiff') or not p.is_file():continue
            try:
                info=sf.info(str(p)); digest=_hash(p)
                con.execute('INSERT OR REPLACE INTO recordings VALUES (?,?,?,?,?,?,?)',(str(p.resolve()),digest,info.duration,info.samplerate,info.channels,p.stat().st_size,time.time()));count+=1
            except (OSError,RuntimeError,ValueError) as e:errors.append((str(p),str(e)))
        con.commit()
        duplicates=con.execute('SELECT sha256,COUNT(*) FROM recordings GROUP BY sha256 HAVING COUNT(*)>1').fetchall()
        return {'indicizzate':count,'duplicati_hash':len(duplicates),'errori':errors,'database':str(db)}
    finally:con.close()

def search_archive(db,term=''):
    con=sqlite3.connect(db)
    try:return con.execute('SELECT path,ROUND(seconds,2),samplerate,channels FROM recordings WHERE path LIKE ? ORDER BY path LIMIT 100',(f'%{term}%',)).fetchall()
    finally:con.close()

def annotate(db,audio,start,end,label,annotator,notes=''):
    if start<0 or end<=start or not label.strip() or not annotator.strip():raise ValueError('Intervallo, etichetta o annotatore non valido')
    info=sf.info(audio)
    if end>info.duration:raise ValueError('Annotazione oltre la durata audio')
    con=sqlite3.connect(db)
    try:
        con.execute('CREATE TABLE IF NOT EXISTS annotations (id INTEGER PRIMARY KEY, audio TEXT, start REAL, end REAL, label TEXT, annotator TEXT, notes TEXT, created REAL, supersedes INTEGER)')
        con.execute('INSERT INTO annotations(audio,start,end,label,annotator,notes,created,supersedes) VALUES(?,?,?,?,?,?,?,NULL)',(str(Path(audio).resolve()),start,end,label,annotator,notes,time.time()))
        con.commit();return con.execute('SELECT last_insert_rowid()').fetchone()[0]
    finally:con.close()

def export_annotations(db,csv_file):
    con=sqlite3.connect(db)
    try:
        rows=con.execute('SELECT id,audio,start,end,label,annotator,notes,created,supersedes FROM annotations ORDER BY audio,start').fetchall()
    finally:con.close()
    with open(csv_file,'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['id','audio','start_s','end_s','label','annotator','notes','created_unix','supersedes']);w.writerows(rows)
    return len(rows)

def long_term(audio,out,block_seconds=60):
    """RMS e PSD per intervalli; LTSA numerica a bande, lettura in streaming."""
    if block_seconds<=0:raise ValueError('Durata blocco non valida')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with sf.SoundFile(audio) as f:
        fs=f.samplerate; n=max(1,int(fs*block_seconds));start=0
        while True:
            x=f.read(n,dtype='float64',always_2d=True)
            if len(x)==0:break
            mono=x.mean(axis=1);rms=float(np.sqrt(np.mean(mono**2)))
            freqs,power=signal.welch(mono,fs,nperseg=min(4096,len(mono)))
            bands=[(0,100),(100,1000),(1000,10000),(10000,fs/2)]
            energies=[]
            for low,high in bands:
                m=(freqs>=low)&(freqs<min(high,fs/2))
                energies.append(float(np.trapezoid(power[m],freqs[m])) if m.sum()>1 else 0.)
            rows.append([round(start/fs,4),round((start+len(x))/fs,4),20*np.log10(max(rms,1e-12)),*energies]);start+=len(x)
    path=out/'monitoraggio_temporale.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['inizio_s','fine_s','rms_dBFS','energia_0_100Hz','energia_100_1000Hz','energia_1000_10000Hz','energia_10000_NyquistHz']);w.writerows(rows)
    (out/'LEGGIMI_monitoraggio.txt').write_text('Monitoraggio per blocchi e bande spettrali. Non e una LTSA grafica completa. RMS in dBFS, energie digitali non calibrate.\n',encoding='utf-8')
    return path

def calibrated_levels(audio,out,sensitivity_pa_per_unit=None,block_seconds=10):
    """SPL e SEL riferiti a 1 uPa solo se noto il fattore Pa/unità digitale."""
    if sensitivity_pa_per_unit is not None and sensitivity_pa_per_unit<=0:raise ValueError('Calibrazione non valida')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with sf.SoundFile(audio) as f:
        fs=f.samplerate;n=max(1,int(fs*block_seconds));start=0
        while True:
            x=f.read(n,dtype='float64',always_2d=True)
            if len(x)==0:break
            y=x.mean(axis=1);rms=np.sqrt(np.mean(y*y));sec=len(y)/fs
            spl=20*np.log10(max(rms*sensitivity_pa_per_unit/1e-6,1e-30)) if sensitivity_pa_per_unit else None
            sel=spl+10*np.log10(sec) if spl is not None else None
            rows.append([start/fs,sec,20*np.log10(max(rms,1e-12)),spl,sel]);start+=len(x)
    path=out/'livelli_acustici.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['inizio_s','durata_s','rms_dBFS','SPL_dB_re_1uPa','SEL_dB_re_1uPa2s']);w.writerows(rows)
    (out/'LEGGIMI_calibrazione.txt').write_text('SPL/SEL validi soltanto con fattore di calibrazione documentato (Pa per unita digitale), che includa catena di acquisizione. Nessuna correzione di risposta in frequenza o idrofono.\n',encoding='utf-8')
    return path

def localize_pair(audio,out,spacing_m,speed_m_s=1500,max_seconds=60):
    """Stima TDOA e angolo approssimato con due canali sincronizzati, non posizione 2D/3D."""
    if spacing_m<=0 or speed_m_s<=0:raise ValueError('Geometria non valida')
    with sf.SoundFile(audio) as f:
        if f.channels!=2:raise ValueError('Servono esattamente due canali sincronizzati')
        fs=f.samplerate;x=f.read(min(f.frames,int(fs*max_seconds)),always_2d=True)
    if len(x)<4:raise ValueError('Registrazione troppo breve')
    a=x[:,0]-np.mean(x[:,0]);b=x[:,1]-np.mean(x[:,1])
    max_lag=min(len(x)-1,int(np.ceil(spacing_m/speed_m_s*fs)))
    corr=signal.correlate(a,b,mode='full',method='fft');lags=signal.correlation_lags(len(a),len(b),'full')
    mask=np.abs(lags)<=max_lag
    lag=int(lags[mask][np.argmax(corr[mask])]);delay=lag/fs
    ratio=np.clip(delay*speed_m_s/spacing_m,-1,1)
    result={'ritardo_s':delay,'angolo_gradi_rispetto_perpendicolare':float(np.degrees(np.arcsin(ratio))),'campioni_ritardo':lag,'ambiguita':'Due idrofoni: direzione ambigua, non localizzazione 2D o 3D','distanza_m':spacing_m,'velocita_suono_m_s':speed_m_s}
    Path(out).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8');return result

def validate_labels(csv_file,out):
    """Metriche predizioni con etichette umane indipendenti, colonne truth,prediction."""
    from sklearn.metrics import classification_report,confusion_matrix,balanced_accuracy_score
    with open(csv_file,encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if not rows or any(not r.get('truth') or not r.get('prediction') for r in rows):raise ValueError('CSV richiede colonne truth e prediction non vuote')
    truth=[r['truth'] for r in rows];pred=[r['prediction'] for r in rows]
    labels=sorted(set(truth+pred))
    report=classification_report(truth,pred,labels=labels,zero_division=0)
    matrix=confusion_matrix(truth,pred,labels=labels)
    result=f'Campioni: {len(rows)}\nBalanced accuracy: {balanced_accuracy_score(truth,pred):.4f}\nClassi: {labels}\nMatrice di confusione (righe verita, colonne predizione):\n{matrix}\n{report}\nAttenzione: questi valori non dimostrano indipendenza del dataset o validita in campo.\n'
    Path(out).write_text(result,encoding='utf-8');return result

def realtime_monitor(seconds=10,fs=16000):
    """Monitoraggio microfono locale opzionale; nessun ascolto continuo in background."""
    if not 0<seconds<=600 or not 8000<=fs<=192000:raise ValueError('Parametri non validi')
    try:import sounddevice as sd
    except ImportError as e:raise RuntimeError('Per il microfono: python -m pip install sounddevice') from e
    print('Acquisizione microfono locale per',seconds,'secondi. Nessun audio viene salvato.')
    x=sd.rec(int(seconds*fs),samplerate=fs,channels=1,dtype='float32');sd.wait()
    return {'durata_s':seconds,'rms_dBFS':float(20*np.log10(max(np.sqrt(np.mean(x*x)),1e-12))),'picco':float(np.max(np.abs(x)))}

def menu():
    while True:
        print('\nRICERCA INTEGRATA - originale audio sempre conservato')
        print('1. Indicizza archivio SQLite e rileva duplicati')
        print('2. Cerca nell archivio')
        print('3. Aggiungi annotazione umana')
        print('4. Esporta annotazioni CSV')
        print('5. Monitoraggio lungo termine a blocchi')
        print('6. SPL/SEL calibrati (se calibrazione disponibile)')
        print('7. Direzione da due idrofoni sincronizzati')
        print('8. Valida classificazioni da CSV')
        print('9. Microfono in tempo reale (opzionale)')
        print('10. Ricerca estesa 5.0: LTSA, array 2D/3D, revisione, terzi ottava, monitoraggio')
        print('0. Indietro')
        c=input('Scelta: ').strip()
        if c=='0':return
        try:
            if c=='1':print(archive(input('Database SQLite: ').strip(),input('Cartella registrazioni: ').strip()))
            elif c=='2':
                for row in search_archive(input('Database SQLite: ').strip(),input('Testo da cercare: ').strip()):print(row)
            elif c=='3':
                db=input('Database SQLite: ').strip();audio=input('Audio: ').strip()
                start=float(input('Inizio secondi: '));end=float(input('Fine secondi: '))
                print('Annotazione:',annotate(db,audio,start,end,input('Etichetta: '),input('Annotatore: '),input('Note: ')))
            elif c=='4':print('Esportate:',export_annotations(input('Database SQLite: '),input('CSV destinazione: ')))
            elif c=='5':print(long_term(input('Audio: '),input('Cartella rapporto: ')))
            elif c=='6':
                audio=input('Audio: ');out=input('Cartella rapporto: ');v=input('Pa per unita digitale (vuoto se sconosciuto): ').strip()
                print(calibrated_levels(audio,out,float(v) if v else None))
            elif c=='7':print(localize_pair(input('Audio stereo: '),input('JSON destinazione: '),float(input('Distanza idrofoni metri: ')),float(input('Velocita suono m/s [1500]: ') or '1500')))
            elif c=='8':print(validate_labels(input('CSV truth,prediction: '),input('TXT rapporto: ')))
            elif c=='9':print(realtime_monitor(float(input('Secondi [10]: ') or '10')))
            elif c=='10':
                from ricerca_estesa import menu as menu_esteso
                menu_esteso()
            else:print('Scelta non valida')
        except (ValueError,OSError,RuntimeError,sqlite3.Error) as e:print('Operazione non completata:',e)
