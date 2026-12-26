"""Controlli esplorativi aggiuntivi, senza alterare gli audio originali."""
from pathlib import Path
import csv

from somiglianze_5610 import candidati_audio

def specie_escluse_storico(path):
    import numpy as np
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import balanced_accuracy_score
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); cols=[k for k in (reader.fieldnames or []) if k.startswith('f_')]; rows=list(reader)
    if not cols or not rows: raise ValueError('CSV senza caratteristiche')
    X=np.array([[float(r[k]) for k in cols] for r in rows]); y=np.array([r['specie'].strip() for r in rows]); g=np.array([r['gruppo'].strip() for r in rows]); classes=set(y)
    if len(classes)<3 or not np.isfinite(X).all() or '' in classes or '' in g: raise ValueError('Servono almeno tre specie, gruppi e valori finiti')
    out=[]
    for unknown in sorted(classes):
        u=y==unknown; known=np.flatnonzero(~u & ~np.isin(g,g[u])); test_unknown=np.flatnonzero(u)
        if len(set(y[known]))<2 or len(set(g[known]))<2: continue
        for a,b in GroupShuffleSplit(n_splits=20,test_size=.3,random_state=42).split(X[known],y[known],g[known]):
            a,b=known[a],known[b]
            if set(y[a])!=classes-{unknown} or set(y[b])!=set(y[a]): continue
            m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(X[a],y[a]); pk=m.predict_proba(X[b]); pu=m.predict_proba(X[test_unknown]);
            out.append({'specie_esclusa':unknown,'n_sconosciuti':len(test_unknown),'n_noti':len(b),'soglia_fissa':.6,'rifiuto_sconosciuti':float((pu.max(1)<.6).mean()),'rifiuto_noti':float((pk.max(1)<.6).mean()),'accuratezza_noti':float(balanced_accuracy_score(y[b],m.predict(X[b]))) }); break
    return {'prove':out,'nota':'Specie escluse e gruppi disgiunti; soglia fissa non calibrata, nessuna certificazione open-set. Prove impossibili omesse.'}


def specie_escluse(path):
    """Tre partizioni disgiunte: addestramento, calibrazione, test; specie esclusa mai usata per tarare."""
    import numpy as np
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import balanced_accuracy_score
    from open_set_5610 import leave_one_class_out
    from bioacustica_ml import _train_pipe, _model_data, read_csv
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,strict=True); names=reader.fieldnames or []; cols=[k for k in names if k.startswith('f_')]; rows=list(reader)
    if not rows or len(set(names))!=len(names) or any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('CSV incompleto o non valido')
    if 'label' in names and ('group' in names or 'path' in names):
        X,y,g=_model_data(read_csv(path))
    else:
        if not cols or not {'specie','gruppo'}.issubset(names) or any(not r[k].strip() for r in rows for k in ['specie','gruppo']+cols): raise ValueError('CSV incompleto o non valido')
        X=np.array([[float(r[k]) for k in cols] for r in rows]); y=np.array([r['specie'].strip() for r in rows]); g=np.array([r['gruppo'].strip() for r in rows])
        if not np.isfinite(X).all(): raise ValueError('Servono valori finiti')
    if len(set(y))<3: raise ValueError('Servono almeno tre specie')
    return leave_one_class_out(X,y,g,_train_pipe)
