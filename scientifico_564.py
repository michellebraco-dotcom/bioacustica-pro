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

def _sha256_file(path, limite_byte=None):
    h=hashlib.sha256(); letti=0
    with Path(path).open('rb') as f:
        while limite_byte is None or letti<limite_byte:
            chunk=f.read(1024*1024 if limite_byte is None else min(1024*1024,limite_byte-letti))
            if not chunk: break
            h.update(chunk); letti+=len(chunk)
    if limite_byte is not None and letti!=limite_byte: raise ValueError('File CSV più corto dei byte confermati')
    return h.hexdigest()

def _eventi_csv_confermati(path, offset, eventi_attesi, limite):
    """Valida esattamente i byte confermati e restituisce gli eventi da mostrare."""
    import json
    p=Path(path)
    if p.stat().st_size<offset: raise ValueError('CSV più corto dei byte confermati')
    eventi=[]
    with p.open('rb') as check:
        header=check.readline()
        if header.rstrip(b'\r\n')!=b'inizio_secondi,opposizione,picchi,rms': raise ValueError('Intestazione CSV invalida')
        count=0
        while check.tell()<offset:
            line=check.readline()
            if not line or check.tell()>offset: raise ValueError('Riga CSV non valida')
            values=next(csv.reader([line.decode('ascii')],strict=True))
            if len(values)!=4: raise ValueError('Riga CSV non valida')
            inizio=float(values[0]); opposizione=json.loads(values[1]); picchi=json.loads(values[2]); rms=json.loads(values[3])
            if not math.isfinite(inizio) or not isinstance(opposizione,list) or not isinstance(picchi,list) or not isinstance(rms,list): raise ValueError('Valori CSV non validi')
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in picchi+rms): raise ValueError('Valori CSV non finiti')
            count+=1
            if len(eventi)<limite: eventi.append(dict(inizio_secondi=inizio,opposizione=opposizione,picchi=picchi,rms=rms))
        if check.tell()!=offset or count!=eventi_attesi: raise ValueError('Conteggi CSV e checkpoint non concordano')
    return eventi

def finestre_audio(path, secondi=1, limite=1000, eventi_csv=None, riprendi=False):
    if not eventi_csv:
        return _finestre_audio_impl(path, secondi=secondi, limite=limite,
                                    eventi_csv=None, riprendi=riprendi)
    from protezioni_5610 import blocco_esclusivo
    target=Path(eventi_csv).resolve()
    lock=target.with_name(target.name+'.lock')
    with blocco_esclusivo(lock, descrizione=f'CSV finestre audio {target}'):
        return _finestre_audio_impl(path, secondi=secondi, limite=limite,
                                    eventi_csv=eventi_csv, riprendi=riprendi)

def _finestre_audio_impl(path, secondi=1, limite=1000, eventi_csv=None, riprendi=False):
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
    def stato_data(status,error,windows,events,offset,digest=None):
        data=dict(formato=2,stato=status,origine=identity,secondi_finestra=secondi,
            finestre_confermate=windows,eventi_confermati=events,byte_confermati=offset,finestre_attese=expected,
            csv_finale=str(target),csv_parziale=str(partial),errore=error)
        if digest is not None: data['csv_sha256']=digest
        return data
    def progress(status,error=None):
        if not stream or committed is None: return
        stream.flush(); os.fsync(stream.fileno())
        windows,events,offset=committed
        # L'hash dei soli byte confermati serve a riconciliare un guasto
        # dopo la pubblicazione senza fidarsi del solo nome del file.
        digest=_sha256_file(partial,offset) if status in ('pronto','completo','interrotto') else None
        _state_update(state,stato_data(status,error,windows,events,offset,digest))
    try:
        with sf.SoundFile(path) as f:
            n=max(1,int(secondi*f.samplerate)); c=f.channels
            if n*c>2_000_000 or c>64: raise ValueError('Finestra o numero canali eccessivo')
            expected=(len(f)+n-1)//n
            if target:
                from protezioni_5610 import verifica_spazio, stima_byte_csv_finestre
                # Prima di creare o riprendere: stima prudente di tutte le
                # righe evento possibili, non solo di quelle già viste.
                verifica_spazio(target, stima_byte_csv_finestre(expected, c),
                                descrizione='CSV finestre audio')
                if riprendi:
                    if not state.exists():
                        if target.exists(): raise FileExistsError('CSV finale già presente ma stato assente: provenienza non verificabile, non sovrascrivo né dichiaro completo')
                        raise ValueError('Stato CSV assente: ripresa impossibile')
                    try: saved=json.loads(state.read_text(encoding='utf-8'))
                    except (OSError,ValueError) as e: raise ValueError('Stato CSV illeggibile: ripresa rifiutata') from e
                    if (not isinstance(saved,dict) or saved.get('formato')!=2
                        or saved.get('stato') not in ('in_corso','interrotto','pronto','completo')
                        or saved.get('origine')!=identity or saved.get('secondi_finestra')!=secondi
                        or saved.get('csv_finale')!=str(target) or saved.get('csv_parziale')!=str(partial)
                        or saved.get('finestre_attese')!=expected):
                        raise ValueError('Checkpoint incompatibile: audio, percorso o parametri diversi')
                    try: tot,anomalie,offset=[saved[k] for k in ('finestre_confermate','eventi_confermati','byte_confermati')]
                    except KeyError as e: raise ValueError('Checkpoint incompleto: conteggi assenti') from e
                    if (not all(type(v) is int for v in (tot,anomalie,offset)) or not 0<=anomalie<=tot<=expected or offset<=0):
                        raise ValueError('Conteggi checkpoint non validi')
                    if target.exists():
                        # Riconciliazione di un guasto dopo os.link: il finale
                        # si dichiara completo solo se stato, conteggi,
                        # contenuto ed eventuale hash concordano. In caso di
                        # dubbio finale e parziale restano entrambi intatti.
                        if saved.get('stato') not in ('pronto','interrotto','completo') or tot!=expected:
                            raise ValueError('CSV finale presente ma checkpoint non completo: entrambi conservati, ripresa rifiutata')
                        if target.stat().st_size!=offset:
                            raise ValueError('CSV finale e checkpoint differiscono nei byte: entrambi conservati, ripresa rifiutata')
                        digest=_sha256_file(target)
                        if saved.get('csv_sha256') is not None and saved.get('csv_sha256')!=digest:
                            raise ValueError('Hash CSV finale diverso dal checkpoint: entrambi conservati, ripresa rifiutata')
                        eventi=_eventi_csv_confermati(target,offset,anomalie,limite)
                        if partial.exists():
                            if partial.stat().st_size!=offset or _sha256_file(partial)!=digest:
                                raise ValueError('CSV finale e parziale differiscono: entrambi conservati, ripresa rifiutata')
                        # Prima lo stato completo, poi la rimozione del
                        # parziale: un guasto in una delle due fasi lascia
                        # una situazione che la ripresa può ripetere.
                        _state_update(state,stato_data('completo',None,tot,anomalie,offset,digest))
                        if partial.exists(): partial.unlink()
                        return {'stato':'completo','finestre':tot,'finestre_con_avvisi':anomalie,'eventi':eventi,
                            'eventi_omessi':anomalie-len(eventi),'eventi_csv':str(target),'stato_csv':str(state),
                            'csv_sha256':digest,'riconciliato':True,'tempo_secondi':time.perf_counter()-t,
                            'nota':'Soglie indicative, non calibrazione idrofonica'}
                    if saved.get('stato')=='completo':
                        raise ValueError('Stato completo ma CSV finale assente: ripresa rifiutata')
                    if not partial.exists() or offset>partial.stat().st_size:
                        raise ValueError('CSV parziale assente o più corto dei byte confermati')
                    # Verifica i soli byte confermati prima di troncare la parte non durevole.
                    # Il CSV prodotto contiene esclusivamente ASCII; offset testuale equivale ai byte.
                    eventi=_eventi_csv_confermati(partial,offset,anomalie,limite)
                    if saved.get('csv_sha256') is not None and saved.get('csv_sha256')!=_sha256_file(partial,offset):
                        raise ValueError('Hash CSV parziale diverso dal checkpoint: ripresa rifiutata')
                    stream=partial.open('r+',encoding='utf-8',newline='')
                    stream.seek(offset);stream.truncate()
                    committed=(tot,anomalie,offset); writer=csv.writer(stream)
                    f.seek(min(tot*n,len(f)))
                else:
                    if target.exists(): raise FileExistsError('CSV finale già presente: non sovrascrivo')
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
                    if tot%128==0:
                        progress('in_corso')
                        from protezioni_5610 import verifica_spazio, stima_byte_csv_finestre
                        verifica_spazio(target, stima_byte_csv_finestre(max(0,expected-tot), c),
                                        descrizione='continuazione CSV finestre audio')
        if stream:
            st=Path(path).stat()
            if (st.st_size,st.st_mtime_ns)!=(identity['size'],identity['mtime_ns']): raise ValueError('Audio modificato durante l’analisi')
            progress('pronto')
            os.link(partial,target)
            # Non dichiarare completo un finale non verificato: contenuto
            # e hash devono coincidere con i byte confermati del parziale.
            if target.stat().st_size!=committed[2] or _sha256_file(target)!=_sha256_file(partial,committed[2]):
                raise ValueError('Verifica CSV finale fallita: finale e parziale conservati')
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
        'csv_sha256':_sha256_file(target) if target else None,'riconciliato':False,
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
