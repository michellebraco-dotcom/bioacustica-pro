"""Validazione esplorativa su caratteristiche numeriche, non certificazione biologica."""
import csv, time, subprocess, sys, json, hashlib
from pathlib import Path

def valida_ml(path):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, log_loss
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,strict=True); names=reader.fieldnames or []
        features=[n for n in names if n.startswith('f_')]
        if not features or not {'specie','gruppo'}.issubset(names) or len(set(names))!=len(names): raise ValueError('Richieste specie, gruppo e colonne numeriche f_')
        rows=list(reader)
    if not rows or any(None in r or any(v is None or not v.strip() for v in r.values()) for r in rows): raise ValueError('Righe incomplete')
    X=np.array([[float(r[k]) for k in features] for r in rows]); y=np.array([r['specie'] for r in rows]); g=np.array([r['gruppo'] for r in rows]); classes=np.unique(y)
    if not np.isfinite(X).all() or len(classes)<2: raise ValueError('Caratteristiche non finite o classi insufficienti')
    def folds(x,y,g,n):
        out=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=42).split(x,y,g))
        if any(set(y[a])!=set(classes) or set(y[b])!=set(classes) or set(g[a])&set(g[b]) for a,b in out): raise ValueError('Gruppi insufficienti per partizioni con tutte le classi')
        return out
    results=[]
    for a,b in folds(X,y,g,3):
        inner=folds(X[a],y[a],g[a],3)
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
        search=GridSearchCV(model,{'logisticregression__C':[.1,1,10]},cv=inner,scoring='balanced_accuracy',error_score='raise'); search.fit(X[a],y[a])
        calibrated=CalibratedClassifierCV(search.best_estimator_,cv=inner,method='sigmoid'); calibrated.fit(X[a],y[a]); p=calibrated.predict_proba(X[b]); pred=calibrated.classes_[p.argmax(axis=1)]
        results.append({'accuratezza_bilanciata':float(balanced_accuracy_score(y[b],pred)),'log_loss':float(log_loss(y[b],p,labels=classes)),'rifiuti_soglia_0_6':int((p.max(axis=1)<.6).sum()),'test_n':len(b)})
    return {'fold':results,'media_balanced_accuracy':float(np.mean([r['accuratezza_bilanciata'] for r in results])),'nota':'CV annidata per gruppi; soglia illustrativa non validata per specie sconosciute. Nessun holdout esterno. Caratteristiche devono essere estratte senza leakage.'}

def duplicati(path):
    import soundfile as sf
    import numpy as np
    from collections import defaultdict
    groups=defaultdict(list)
    for p in sorted(Path(path).glob('*.wav')):
        h=hashlib.sha256()
        with sf.SoundFile(p) as f:
            h.update(f'{f.samplerate}:{f.channels}:'.encode())
            for b in f.blocks(blocksize=65536,dtype='float64',always_2d=True): h.update(np.asarray(b,dtype='<f8').tobytes())
        groups[h.hexdigest()].append(p.name)
    return {'file':sum(map(len,groups.values())),'duplicati_pcm':[v for v in groups.values() if len(v)>1],'nota':'PCM identico anche con metadati differenti; non rileva versioni ritagliate o ricampionate'}

def benchmark(path):
    from scientifico_564 import finestre_audio
    start=time.perf_counter(); cpu=time.process_time(); r=finestre_audio(path)
    r['tempo_parete']=time.perf_counter()-start; r['cpu_secondi']=time.process_time()-cpu
    try:
        import resource
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        r['picco_rss_byte_processo']=peak if sys.platform=='darwin' else peak*1024
    except ImportError: r['picco_rss_byte_processo']='Non disponibile su questo sistema'
    return r

def vulnerabilita():
    import importlib.util
    if getattr(sys,'frozen',False): raise RuntimeError('Audit pip: avviare il Programma con il Python dedicato, non l’app compilata')
    if importlib.util.find_spec('pip_audit') is None: raise RuntimeError('Installare facoltativamente pip-audit; richiede accesso alla rete')
    p=subprocess.run([sys.executable,'-m','pip_audit','--format','json'],capture_output=True,text=True,timeout=180)
    if p.returncode not in (0,1): raise RuntimeError(p.stderr)
    try: result=json.loads(p.stdout)
    except ValueError as e: raise RuntimeError('Audit non completato: '+p.stderr) from e
    return {'esito':p.returncode,'risultato':result,'nota':'Audit ambiente corrente, non certificazione sicurezza'}
