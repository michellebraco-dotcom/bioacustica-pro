"""Indice spettrale SQLite: ripresa transazionale fra finestre audio."""
from pathlib import Path
import tempfile, sqlite3, json, math, hashlib, shutil

def _catalog(root):
    files=[]
    for p in sorted(root.iterdir()):
        if p.suffix.lower()!='.wav' or not p.is_file(): continue
        st=p.stat()
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        if (p.stat().st_size,p.stat().st_mtime_ns)!=(st.st_size,st.st_mtime_ns):
            raise ValueError('File modificato durante la lettura: '+p.name)
        files.append([p.name,st.st_size,st.st_mtime_ns,h.hexdigest()])
    return files

def candidati_audio(directory,soglia=.96,banda=96000,limite=20000,checkpoint=None,anteprima=1000):
    # Il blocco va acquisito prima di aprire SQLite: due riprese sullo
    # stesso checkpoint non devono neppure contendersi il database.
    if checkpoint is None:
        return _candidati_audio_impl(directory,soglia=soglia,banda=banda,limite=limite,
                                     checkpoint=None,anteprima=anteprima)
    from protezioni_5610 import blocco_esclusivo
    cp=Path(checkpoint).resolve()
    with blocco_esclusivo(cp.with_name(cp.name+'.lock'),
                          descrizione=f'checkpoint somiglianze {cp}'):
        return _candidati_audio_impl(directory,soglia=soglia,banda=banda,limite=limite,
                                     checkpoint=checkpoint,anteprima=anteprima)

def _candidati_audio_impl(directory,soglia=.96,banda=96000,limite=20000,checkpoint=None,anteprima=1000):
    import numpy as np
    import soundfile as sf
    if not math.isfinite(soglia) or not 0<soglia<=1 or not math.isfinite(banda) or banda<=10 or not isinstance(limite,int) or limite<1 or not isinstance(anteprima,int) or anteprima<1: raise ValueError('Parametri non validi')
    root=Path(directory).resolve()
    if not root.is_dir(): raise ValueError('Cartella inesistente')
    catalog=_catalog(root)
    config=json.dumps(dict(formato=1,root=str(root),catalogo=catalog,soglia=soglia,banda=banda),sort_keys=True)
    automatic=checkpoint is None
    if automatic: checkpoint=Path(tempfile.mkdtemp(prefix='bioacustica_somiglianze_'))/'indice.sqlite3'
    path=Path(checkpoint).resolve()
    if path.suffix.lower() not in ('.sqlite','.sqlite3','.db'): raise ValueError('Usare un percorso checkpoint SQLite (.sqlite3)')
    if path.exists() and not path.is_file(): raise ValueError('Checkpoint non valido')
    db=sqlite3.connect(path,timeout=2)
    success=False; result=None
    try:
        db.execute('PRAGMA locking_mode=EXCLUSIVE')
        db.execute('PRAGMA synchronous=FULL')
        db.execute('PRAGMA cache_size=-8192')
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not tables:
            with db:
                db.execute('CREATE TABLE meta(config TEXT, file INTEGER, window INTEGER, signatures INTEGER, windows INTEGER)')
                db.execute('INSERT INTO meta VALUES(?,0,0,0,0)',(config,))
                db.execute('CREATE TABLE signatures(file INTEGER, window INTEGER, channel INTEGER, bucket INTEGER, vector BLOB, PRIMARY KEY(file,window,channel))')
                db.execute('CREATE INDEX buckets ON signatures(bucket,file)')
                db.execute('CREATE TABLE matches(a INTEGER,b INTEGER,wa INTEGER,wb INTEGER,PRIMARY KEY(a,b,wa,wb)) WITHOUT ROWID')
        if not {'meta','signatures','matches'}.issubset({r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}): raise ValueError('Database non riconosciuto')
        row=db.execute('SELECT * FROM meta').fetchall()
        if len(row)!=1 or row[0][0]!=config: raise ValueError('Catalogo o parametri cambiati: usare un nuovo checkpoint')
        _,file_no,window,count,windows=row[0]
        processed=0; coverage=[]
        edges=np.geomspace(10,max(20,banda),129)
        for name,*_ in catalog:
            with sf.SoundFile(root/name) as f:
                if f.samplerate*f.channels>4000000: raise ValueError('Finestra troppo grande')
                coverage.append(dict(file=name,canali=f.channels,banda_hz=min(banda,f.samplerate/2)))
        from protezioni_5610 import verifica_spazio, stima_byte_sqlite_somiglianze
        finestre_totali=0; canali_massimi=1
        for name,*_ in catalog:
            with sf.SoundFile(root/name) as f:
                finestre_totali += (len(f)+f.samplerate-1)//f.samplerate
                canali_massimi=max(canali_massimi,f.channels)
        verifica_spazio(path, stima_byte_sqlite_somiglianze(
            finestre_totali, canali_massimi,
            path.stat().st_size if path.exists() else 0),
            descrizione='checkpoint SQLite somiglianze')
        while file_no<len(catalog) and processed<limite:
            name=catalog[file_no][0]
            with sf.SoundFile(root/name) as f:
                rate=f.samplerate
                f.seek(min(window*rate,len(f)))
                while processed<limite:
                    b=f.read(rate,dtype='float32',always_2d=True)
                    if len(b)==0:
                        with db: db.execute('UPDATE meta SET file=?,window=0',(file_no+1,))
                        file_no+=1; window=0; break
                    if not np.isfinite(b).all(): raise ValueError('Audio non finito: '+name)
                    vectors=[]
                    if len(b)>=max(1,rate//2):
                        freq=np.fft.rfftfreq(len(b),1/rate)
                        for ch,x in enumerate(b.T):
                            if np.std(x)<1e-6: continue
                            power=abs(np.fft.rfft((x-x.mean())*np.hanning(len(x))))**2
                            v=np.histogram(freq,bins=edges,weights=power)[0]; norm=np.linalg.norm(v)
                            if norm and np.isfinite(norm):
                                v=(v/norm).astype('<f4'); vectors.append((ch,int(v.argmax()),v))
                    # Tutte le corrispondenze e l'avanzamento della finestra sono un'unica transazione.
                    with db:
                        for ch,key,v in vectors:
                            cursor=db.execute('SELECT file,window,vector FROM signatures WHERE bucket=? AND file<?',(key,file_no))
                            while True:
                                block=cursor.fetchmany(512)
                                if not block: break
                                old=np.asarray([np.frombuffer(w,dtype='<f4') for _,_,w in block])
                                scores=np.einsum('ij,j->i',old,v)
                                db.executemany('INSERT OR IGNORE INTO matches VALUES(?,?,?,?)',
                                    [(block[int(i)][0],file_no,block[int(i)][1],window) for i in np.flatnonzero(scores>=soglia)])
                            db.execute('INSERT INTO signatures VALUES(?,?,?,?,?)',(file_no,window,ch,key,v.tobytes()))
                        db.execute('UPDATE meta SET window=?,signatures=?,windows=?',(window+1,count+len(vectors),windows+1))
                    count+=len(vectors); windows+=1; window+=1; processed+=1
                    if windows%128==0:
                        # Crescita reale del DB inclusa: se le corrispondenze
                        # crescono molto, la riserva segue la dimensione.
                        verifica_spazio(path, stima_byte_sqlite_somiglianze(
                            max(0,finestre_totali-windows), canali_massimi,
                            path.stat().st_size if path.exists() else 0),
                            descrizione='continuazione checkpoint SQLite somiglianze')
                # Segna fine file anche quando il budget coincide esattamente con l'ultimo blocco.
                if window and window*rate>=len(f):
                    with db: db.execute('UPDATE meta SET file=?,window=0',(file_no+1,))
                    file_no+=1; window=0
        # I file devono essere ancora quelli indicizzati. Se mutati, non dichiarare il risultato valido.
        for name,size,mtime,_ in catalog:
            st=(root/name).stat()
            if (st.st_size,st.st_mtime_ns)!=(size,mtime): raise ValueError('Catalogo modificato durante il calcolo: creare un nuovo checkpoint')
        query='SELECT a,b,COUNT(*) AS n FROM matches GROUP BY a,b HAVING n>=2'
        pairs=db.execute('SELECT COUNT(*) FROM ('+query+')').fetchone()[0]
        candidate=[dict(file_a=catalog[a][0],file_b=catalog[b][0],finestre_simili=n) for a,b,n in db.execute(query+' ORDER BY a,b LIMIT ?',(anteprima,))]
        complete=file_no==len(catalog)
        result=dict(file=len(catalog),copertura=coverage,finestre_canale=count,finestre_lette=windows,
            candidati=candidate,candidati_totali=pairs,candidati_omessi=pairs-len(candidate),
            stato='completo' if complete else 'parziale_riprendibile',file_completati=file_no,
            checkpoint=str(path),nota='Candidati multicanale, non prova identità. Stessa banda dominante: falsi positivi e negativi possibili. Riprendere indicando lo stesso checkpoint; nessuna necessità di dividere il catalogo.')
        success=True
        return result
    finally:
        db.close()
        if automatic and success and result['stato']=='completo' and not result['candidati_omessi']:
            shutil.rmtree(path.parent); result['checkpoint']=None
        elif automatic and not success:
            print('Checkpoint conservato per diagnosi o ripresa:',path)

def esporta_candidati(checkpoint,output_csv):
    from protezioni_5610 import blocco_esclusivo, verifica_spazio
    cp=Path(checkpoint).resolve(); out=Path(output_csv).resolve()
    with blocco_esclusivo(cp.with_name(cp.name+'.lock'),
                          descrizione=f'esportazione somiglianze {cp}'):
        # Stima prudente dal database: l'export CSV non deve partire se
        # non c'è spazio per una copia testuale ampia delle corrispondenze.
        verifica_spazio(out, max(1024*1024, (cp.stat().st_size*4 if cp.exists() else 0)),
                        descrizione='esportazione CSV somiglianze')
        return _esporta_candidati_impl(checkpoint,output_csv)

def _esporta_candidati_impl(checkpoint,output_csv):
    """Esporta tutte le coppie, inclusa indicazione esplicita di eventuale parzialità."""
    import csv,os
    p=Path(checkpoint).resolve()
    if not p.is_file(): raise ValueError('Checkpoint inesistente')
    target=Path(output_csv)
    fd,tmp=tempfile.mkstemp(dir=target.parent,prefix='.somiglianze_')
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as f, sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as db:
            config,file_no,*_=db.execute('SELECT * FROM meta').fetchone()
            catalog=json.loads(config)['catalogo']
            w=csv.writer(f); w.writerow(['file_a','file_b','finestre_simili','stato_catalogo'])
            status='completo' if file_no==len(catalog) else 'parziale_riprendibile'
            for a,b,n in db.execute('SELECT a,b,COUNT(*) AS n FROM matches GROUP BY a,b HAVING n>=2 ORDER BY a,b'):
                w.writerow([catalog[a][0],catalog[b][0],n,status])
            f.flush(); os.fsync(f.fileno())
        os.link(tmp,target)
        return str(target)
    finally: Path(tmp).unlink(missing_ok=True)
