"""Controlli sperimentali, nessuna attribuzione biologica automatica."""
import csv, hashlib, time, os, tempfile, math
from pathlib import Path
from collections import Counter, defaultdict

def atomic_text(path, text):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.rapporto_')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.link(tmp,p) # pubblicazione senza sovrascrittura; fallisce su filesystem non compatibili
    finally:
        os.unlink(tmp)
    return p

def _state_update(path,data):
    import json
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.stato_')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def _source_identity(path):
    p=Path(path).resolve(); before=p.stat(); h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    after=p.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns): raise ValueError('Audio modificato durante la lettura')
    return dict(path=str(p),size=after.st_size,mtime_ns=after.st_mtime_ns,sha256=h.hexdigest())

def finestre_audio(path, secondi=1, limite=1000, eventi_csv=None, riprendi=False):
    import numpy as np
    import soundfile as sf
    import json
    if not math.isfinite(secondi) or secondi<=0 or not isinstance(limite,int) or limite<0: raise ValueError('Parametri finestra non validi')
    t=time.perf_counter(); eventi=[]; tot=0; anomalie=0
    target=Path(eventi_csv).resolve() if eventi_csv else None
    if riprendi and not target: raise ValueError('Per riprendere serve il percorso CSV originale')
    partial=target.with_name(target.name+'.parziale') if target else None
    state=target.with_name(target.name+'.stato.json') if target else None
    stream=None; committed=None; identity=_source_identity(path) if target else None
    def progress(status,error=None):
        if not stream or committed is None: return
        stream.flush(); os.fsync(stream.fileno())
        windows,events,offset=committed
        _state_update(state,dict(formato=2,stato=status,origine=identity,secondi_finestra=secondi,
            finestre_confermate=windows,eventi_confermati=events,byte_confermati=offset,finestre_attese=expected,
            csv_finale=str(target),csv_parziale=str(partial),errore=error))
    try:
        with sf.SoundFile(path) as f:
            n=max(1,int(secondi*f.samplerate)); c=f.channels
            if n*c>2_000_000 or c>64: raise ValueError('Finestra o numero canali eccessivo')
            expected=(len(f)+n-1)//n
            if target:
                if target.exists(): raise FileExistsError('CSV finale già presente: non sovrascrivo')
                if riprendi:
                    saved=json.loads(state.read_text(encoding='utf-8'))
                    if (saved.get('formato')!=2 or saved.get('stato') not in ('in_corso','interrotto','pronto')
                        or saved.get('origine')!=identity or saved.get('secondi_finestra')!=secondi
                        or saved.get('csv_finale')!=str(target) or saved.get('finestre_attese')!=expected):
                        raise ValueError('Checkpoint incompatibile: audio, percorso o parametri diversi')
                    tot,anomalie,offset=[saved[k] for k in ('finestre_confermate','eventi_confermati','byte_confermati')]
                    if (not all(type(v) is int for v in (tot,anomalie,offset)) or not 0<=anomalie<=tot<=expected
                        or not 0<offset<=partial.stat().st_size): raise ValueError('Conteggi checkpoint non validi')
                    # Verifica i soli byte confermati prima di troncare la parte non durevole.
                    # Il CSV prodotto contiene esclusivamente ASCII; offset testuale equivale ai byte.
                    with partial.open('rb') as check:
                        header=check.readline()
                        if header.rstrip(b'\r\n')!=b'inizio_secondi,opposizione,picchi,rms': raise ValueError('Intestazione parziale invalida')
                        count=0
                        while check.tell()<offset:
                            line=check.readline()
                            if not line or check.tell()>offset: raise ValueError('Riga parziale non valida')
                            values=next(csv.reader([line.decode('ascii')],strict=True))
                            if len(values)!=4: raise ValueError('Riga parziale non valida')
                            count+=1
                            if len(eventi)<limite: eventi.append(dict(inizio_secondi=float(values[0]),opposizione=json.loads(values[1]),picchi=json.loads(values[2]),rms=json.loads(values[3])))
                        if check.tell()!=offset or count!=anomalie: raise ValueError('Conteggi CSV e checkpoint non concordano')
                    stream=partial.open('r+',encoding='utf-8',newline='')
                    stream.seek(offset);stream.truncate()
                    committed=(tot,anomalie,offset); writer=csv.writer(stream)
                    f.seek(min(tot*n,len(f)))
                else:
                    if state.exists() or partial.exists(): raise FileExistsError('Analisi precedente presente: riprendere o scegliere un nuovo percorso')
                    stream=partial.open('x',encoding='utf-8',newline='')
                    writer=csv.writer(stream); writer.writerow(['inizio_secondi','opposizione','picchi','rms'])
                    committed=(0,0,stream.tell())
                progress('in_corso')
            else: writer=None
            for b in f.blocks(blocksize=n,dtype='float64',always_2d=True):
                if not np.isfinite(b).all(): raise ValueError('Campioni non finiti')
                rms=np.sqrt(np.mean(b*b,axis=0)); peak=np.max(np.abs(b),axis=0)
                z=b-b.mean(axis=0); norms=np.linalg.norm(z,axis=0); pairs=[]
                for i in range(c):
                    for j in range(i+1,c):
                        if norms[i]*norms[j]>1e-20 and np.dot(z[:,i],z[:,j])/(norms[i]*norms[j])<-.9: pairs.append([i+1,j+1])
                if pairs or (peak>=.999).any() or (rms<1e-5).any():
                    event={'inizio_secondi':tot*n/f.samplerate,'opposizione':pairs,'picchi':peak.tolist(),'rms':rms.tolist()}
                    if writer: writer.writerow([event['inizio_secondi'],json.dumps(pairs),json.dumps(event['picchi']),json.dumps(event['rms'])])
                    anomalie+=1
                    if len(eventi)<limite: eventi.append(event)
                tot+=1
                if stream:
                    committed=(tot,anomalie,stream.tell())
                    if tot%128==0: progress('in_corso')
        if stream:
            st=Path(path).stat()
            if (st.st_size,st.st_mtime_ns)!=(identity['size'],identity['mtime_ns']): raise ValueError('Audio modificato durante l’analisi')
            progress('pronto')
            os.link(partial,target)
            progress('completo')
            stream.close(); stream=None
            partial.unlink()
    except BaseException as e:
        if stream and committed:
            try:
                # Un errore a metà riga non deve mai avanzare il checkpoint.
                stream.seek(committed[2]);stream.truncate()
                progress('interrotto',str(e) or type(e).__name__)
            except OSError: pass
        raise
    finally:
        if stream: stream.close()
    return {'stato':'completo','finestre':tot,'finestre_con_avvisi':anomalie,'eventi':eventi,'eventi_omessi':anomalie-len(eventi),
        'eventi_csv':str(target) if target else None,'stato_csv':str(state) if state else None,
        'tempo_secondi':time.perf_counter()-t,'nota':'Soglie indicative, non calibrazione idrofonica'}

def catalogo_csv(path):
    required={'id','sessione','specie','split','sha256','fonte'}; groups=defaultdict(set); hashes=defaultdict(set); ids=set(); labels=Counter()
    with open(path,encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f,strict=True)
        if not required.issubset(r.fieldnames or []): raise ValueError('Colonne richieste: '+', '.join(sorted(required)))
        for i,row in enumerate(r,2):
            if None in row or any(not row[k] or not row[k].strip() for k in required): raise ValueError(f'Riga incompleta {i}')
            s=row['split'].strip().lower(); h=row['sha256'].strip().lower(); ident=row['id'].strip()
            if s not in {'train','validation','test'} or len(h)!=64 or any(x not in '0123456789abcdef' for x in h) or ident in ids: raise ValueError(f'Split, hash o ID non valido: {i}')
            ids.add(ident); groups[row['sessione'].strip()].add(s); hashes[h].add(s); labels[row['specie'].strip()]+=1
    if not ids: raise ValueError('Catalogo vuoto')
    return {'registrazioni':len(ids),'specie_dichiarate':dict(labels),'sessioni_condivise':{k:sorted(v) for k,v in groups.items() if len(v)>1},'hash_condivisi':{k:sorted(v) for k,v in hashes.items() if len(v)>1},'nota':'Hash dichiarati, non verificati sui WAV; nessuna indipendenza biologica dimostrata'}

def audit_parquet(path, colonne):
    import pyarrow.parquet as pq
    f=pq.ParquetFile(path); counts=Counter(); n=0
    if not colonne or not set(colonne).issubset(f.schema_arrow.names): raise ValueError('Colonne non disponibili')
    for batch in f.iter_batches(batch_size=256,columns=colonne):
        n+=batch.num_rows
        for k,a in zip(colonne,batch.columns): counts[k]+=a.null_count
    return {'righe_lette':n,'righe_attese':f.metadata.num_rows,'valori_nulli':dict(counts),'nota':'Audit strutturale, non verifica tassonomica'}

def spettro_test():
    import numpy as np
    from scipy.signal import stft
    fs=8000; x=np.sin(2*np.pi*1000*np.arange(fs)/fs); f,t,z=stft(x,fs,nperseg=256)
    peak=float(f[np.argmax(np.abs(z[:,1:-1]).mean(axis=1))]); return {'atteso_hz':1000,'misurato_hz':peak,'risoluzione_hz':fs/256,'superato':abs(peak-1000)<=fs/256}
