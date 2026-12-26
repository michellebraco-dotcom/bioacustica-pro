#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bioacustica Pro 3.0: ML scientifico esplorativo, accessibile e offline.

Nessuna classificazione biologica e' verificata senza annotazioni indipendenti.
Librerie ML opzionali: scikit-learn. Il codice non scarica modelli di nascosto.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.spatial.distance import cdist

VERSION_ML = '3.0.0'
MIN_SAMPLES = 256
FEATURE_NAMES = [
    'duration_s','rms_dbfs','peak_dbfs','zero_crossing_rate',
    'spectral_centroid_hz','spectral_bandwidth_hz','spectral_rolloff85_hz',
    'spectral_flatness','spectral_entropy','peak_frequency_hz',
    'spectral_flux','amplitude_modulation_index','onset_density_hz',
    'band_20_100','band_100_500','band_500_2000','band_2000_6000',
    'high_freq_6000_20000','high_freq_20000_80000'
]
EPS = 1e-16


def _sklearn():
    try:
        import sklearn
        return sklearn
    except ImportError as exc:
        raise RuntimeError('Serve scikit-learn: python -m pip install scikit-learn') from exc


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def write_csv(path, fields, rows):
    """Scrittura atomica dei CSV, anche quando l'archivio è sincronizzato."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                         prefix='.bioacustica_', suffix='.tmp',
                                         dir=path.parent, delete=False) as fh:
            tmp = Path(fh.name)
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                         prefix='.bioacustica_', suffix='.tmp',
                                         dir=path.parent, delete=False) as fh:
            tmp = Path(fh.name)
            fh.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')


def _audio_segment(path, start_s=None, end_s=None, channel=1):
    path=Path(path).expanduser().resolve(strict=True)
    with sf.SoundFile(path) as snd:
        if not (1 <= int(channel) <= snd.channels):
            raise ValueError(f'Canale {channel} non disponibile: {path}')
        start=0 if start_s in ('',None) else int(round(float(start_s)*snd.samplerate))
        stop=len(snd) if end_s in ('',None) else int(round(float(end_s)*snd.samplerate))
        if not 0 <= start < stop <= len(snd):
            raise ValueError(f'Intervallo audio non valido: {path}, {start_s}-{end_s}')
        if stop-start > 60*snd.samplerate:
            raise ValueError('Massimo 60 secondi per evento: segmentare prima il file')
        snd.seek(start)
        x=snd.read(stop-start,dtype='float64',always_2d=True)[:,int(channel)-1]
        return x, int(snd.samplerate)


def _features(x, fs):
    x=np.asarray(x,dtype=np.float64)
    if len(x)<MIN_SAMPLES or not np.isfinite(x).all():
        raise ValueError('Evento troppo corto o audio non finito; non estraggo caratteristiche fittizie')
    duration=len(x)/fs
    rms=float(np.sqrt(np.mean(x*x)))
    peak=float(np.max(np.abs(x)))
    zcr=float(np.count_nonzero(np.diff(np.signbit(x))))/max(1,len(x)-1)
    # RMS in frame, per modulazione e attivita' dell'inviluppo
    block=max(64,min(len(x),int(fs*.025)))
    hop=max(16,block//2)
    env=np.array([np.sqrt(np.mean(x[i:i+block]**2)) for i in range(0,len(x)-block+1,hop)])
    mod=float(np.std(env)/(np.mean(env)+EPS)) if len(env)>1 else 0.
    med=float(np.median(env)) if len(env)>1 else 0.
    if len(env)>3:
        peaks,_=signal.find_peaks(env,prominence=max(0.1*float(np.max(env)),0.3*med),distance=2)
        density=float(len(peaks))/duration
    else:density=0.
    nperseg=min(len(x),max(128,int(fs*.04)))
    # A 250kHz evita tempi troppo lunghi; conserva la frequenza originale
    f,t,p=signal.spectrogram(x,fs=fs,window='hann',nperseg=nperseg,
                             noverlap=int(nperseg*.5),scaling='spectrum',mode='psd')
    mean=np.maximum(np.mean(p,axis=1),0)
    total=float(np.sum(mean))+EPS
    norm=mean/total
    centroid=float(np.sum(f*norm))
    bandwidth=float(np.sqrt(np.sum(norm*(f-centroid)**2)))
    rolloff=float(f[min(len(f)-1,int(np.searchsorted(np.cumsum(norm),.85)))])
    flatness=float(np.exp(np.mean(np.log(mean+EPS)))/(np.mean(mean)+EPS))
    ent=float(-np.sum(norm*np.log(norm+EPS))/np.log(max(2,len(norm))))
    peak_freq=float(f[int(np.argmax(mean))])
    if p.shape[1]>1:
        frame_power=np.maximum(p,0)/(np.maximum(np.linalg.norm(p,axis=0),EPS))
        flux=float(np.median(np.linalg.norm(np.diff(frame_power,axis=1),axis=0)))
    else:flux=0.
    out=dict(duration_s=duration,rms_dbfs=20*np.log10(rms+EPS),peak_dbfs=20*np.log10(peak+EPS),
             zero_crossing_rate=zcr,spectral_centroid_hz=centroid,spectral_bandwidth_hz=bandwidth,
             spectral_rolloff85_hz=rolloff,spectral_flatness=flatness,spectral_entropy=ent,
             peak_frequency_hz=peak_freq,spectral_flux=flux,amplitude_modulation_index=mod,
             onset_density_hz=density)
    bands=[(20,100,'band_20_100'),(100,500,'band_100_500'),(500,2000,'band_500_2000'),
           (2000,6000,'band_2000_6000'),(6000,20000,'high_freq_6000_20000'),
           (20000,80000,'high_freq_20000_80000')]
    for lo,hi,key in bands:
        if fs/2 < hi:
            out[key]=None  # Frequenza non osservata: NON assumere assenza di energia
        else:
            out[key]=float(np.sum(norm[(f>=lo)&(f<hi)]))
    return out


def feature_matrix(rows, feature_names=FEATURE_NAMES):
    if not rows: raise ValueError('Dataset vuoto')
    matrix=[]
    for row in rows:
        items=[]
        for name in feature_names:
            raw=row.get(name)
            try:
                val=float(raw) if raw not in ('',None,'None') else np.nan
                items.append(val if np.isfinite(val) else np.nan)
            except (ValueError,TypeError):
                items.append(np.nan)
        matrix.append(items)
    x=np.asarray(matrix,dtype=float)
    if not np.any(np.isfinite(x)):raise ValueError('Nessuna caratteristica numerica valida')
    return x


def _sanitize_matrix(x,median=None,scale=None):
    if median is None:
        median=np.nanmedian(x,axis=0)
        median=np.where(np.isfinite(median),median,0.)
    xi=np.where(np.isfinite(x),x,median)
    if scale is None:
        scale=np.std(xi,axis=0)
        scale=np.where(scale>1e-9,scale,1.)
        center=np.mean(xi,axis=0)
    else:
        center=np.zeros(x.shape[1])
    return xi,median,center,scale


def index_audio(source, output_csv, recursive=True, min_event_s=.08, max_event_s=12., group_by_folder=False):
    """Indicizza file/campionamenti: mai assegna specie da un nome di file."""
    source=Path(source).expanduser().resolve(strict=True)
    if source.is_file() and source.suffix.lower()=='.csv':
        entries=read_csv(source)
        base=source.parent
        required={'path'}
        if not entries or not required.issubset(entries[0]):
            raise ValueError('CSV con colonna path richiesto')
    else:
        extensions={'.wav','.flac','.ogg','.aif','.aiff'}
        paths=sorted([p for p in (source.rglob('*') if recursive else source.iterdir())
                      if p.is_file() and p.suffix.lower() in extensions]) if source.is_dir() else [source]
        entries=[dict(path=str(p),label='',group='',start_s='',end_s='') for p in paths]
        base=source if source.is_dir() else source.parent
    out=[];issues=[];counts=Counter();hash_cache={}
    exclusions=[]
    for i,row in enumerate(entries,1):
        raw_path=Path(row.get('path','')).expanduser()
        audio=raw_path if raw_path.is_absolute() else base/raw_path
        try:
            audio=audio.resolve(strict=True)
            if not audio.is_file():raise FileNotFoundError(audio)
            info=sf.info(str(audio))
            # Senza annotazioni, scansione a finestre non sovrapposte da 3 s;
            # per segnali piu' lunghi evita la falsa etichetta 'unico evento'.
            if row.get('start_s') not in ('',None) or row.get('end_s') not in ('',None):
                slices=[(float(row.get('start_s') or 0),float(row.get('end_s') or info.duration))]
            else:
                step=max(min_event_s,min(3.,max_event_s))
                slices=[(float(a),float(min(info.duration,a+step))) for a in np.arange(0,info.duration,step)
                        if round(min(info.duration,a+step)*info.samplerate)-round(a*info.samplerate) >= math.ceil(min_event_s*info.samplerate-1e-9)]
            if str(audio) not in hash_cache:
                h=hashlib.sha256()
                with audio.open('rb') as fh:
                    for block in iter(lambda: fh.read(1024*1024),b''):
                        h.update(block)
                hash_cache[str(audio)]=h.hexdigest()
            digest=hash_cache[str(audio)]
            group=row.get('group') or (str(audio.parent) if group_by_folder else digest)
            if len(slices)>5000:raise ValueError('Troppi segmenti da un solo file; seleziona un sottoinsieme')
            for j,(a,b) in enumerate(slices):
                # Misura sui campioni realmente letti: evita falsi scarti dovuti alla sottrazione floating point.
                sample_count=round(b*info.samplerate)-round(a*info.samplerate)
                minimum_count=math.ceil(min_event_s*info.samplerate-1e-9)
                if sample_count<minimum_count:
                    exclusions.append(dict(input_row=i, path=str(audio),start_s=a,end_s=b,reason=f'durata {sample_count/info.samplerate:.3f} s inferiore al minimo ML {min_event_s:.3f} s'))
                    continue
                try:
                    if b-a>max_event_s:
                        raise ValueError(f'Evento >{max_event_s}s, suddividere il CSV')
                    x,fs=_audio_segment(audio,a,b,int(row.get('channel') or 1))
                    feats=_features(x,fs)
                    label=(row.get('label') or '').strip()
                    out.append(dict(id=f'e{len(out)+1:06d}',path=str(audio),group=str(group),label=label,
                                    start_s=round(a,6),end_s=round(b,6),sample_rate_hz=fs,
                                    source_sha256=digest,
                                    **feats))
                    counts[str(audio)]+=1
                except (ValueError,RuntimeError) as exc:
                    issues.append(f'{audio} {a:.2f}-{b:.2f}: {exc}')
                    exclusions.append(dict(input_row=i,path=str(audio),start_s=a,end_s=b,reason=str(exc)))
        except (OSError,RuntimeError,ValueError) as exc:
            issues.append(f'{audio}: {exc}')
            exclusions.append(dict(input_row=i,path=str(audio),start_s=row.get('start_s',''),end_s=row.get('end_s',''),reason=str(exc)))
    if not out:raise ValueError('Nessun evento indicizzabile; controlla i file audio e gli intervalli')
    fields=['id','path','group','label','start_s','end_s','sample_rate_hz','source_sha256']+FEATURE_NAMES
    write_csv(output_csv,fields,out)
    write_csv(Path(output_csv).with_suffix('.esclusioni.csv'),['input_row','path','start_s','end_s','reason'],exclusions)
    Path(output_csv).with_suffix('.problemi.txt').write_text('\n'.join(issues) if issues else 'Nessun problema.\n',encoding='utf-8')
    return out,issues


def clustering(table_csv, output_dir, max_clusters=7):
    """K-means con scelta silhouette; non equivale a specie o popolazioni."""
    _sklearn()
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.ensemble import IsolationForest
    rows=read_csv(table_csv); x=feature_matrix(rows)
    n=len(rows)
    if n<4:raise ValueError('Clustering: servono almeno quattro eventi')
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    scaled=StandardScaler().fit_transform(imp.fit_transform(x))
    scores=[]
    for k in range(2,min(max_clusters,n-1)+1):
        labels=KMeans(n_clusters=k,n_init=10,random_state=20261031).fit_predict(scaled)
        if len(set(labels))<2:continue
        sc=float(silhouette_score(scaled,labels))
        scores.append((sc,k))
    if not scores:raise ValueError('Non si distinguono gruppi in questo dataset')
    silhouette,k=max(scores)
    model=KMeans(n_clusters=k,n_init=10,random_state=20261031).fit(scaled)
    labels=model.labels_.tolist()
    anomalous=(IsolationForest(contamination='auto',n_estimators=100,random_state=20261031)
               .fit_predict(scaled)==-1) if n>=10 else np.zeros(n,dtype=bool)
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    data=[dict(id=r['id'],path=r.get('path',''),start_s=r.get('start_s',''),
               cluster=f'gruppo_{labels[i]+1}',anomalia_descrittiva=int(anomalous[i]))
          for i,r in enumerate(rows)]
    write_csv(output_dir/'gruppi_acustici.csv',list(data[0]),data)
    write_json(output_dir/'clustering_parametri.json',dict(k=k,silhouette=silhouette,samples=n,
               algorithm='KMeans, spazio caratteristiche standardizzate',seed=20261031,
               warning='Clustering e anomaly detection non identificano specie o singoli animali'))
    (output_dir/'rapporto_gruppi.txt').write_text(
        f'CLUSTERING ACUSTICO ESPLORATIVO\nEventi: {n}\nGruppi: {k}\nSilhouette: {silhouette:.3f}\n'
        f'Anomalie descrittive: {int(np.sum(anomalous))}\n'
        'La silhouette NON e una probabilita di identificazione biologica.\n',encoding='utf-8')
    return data


def nearest(table_csv, query_id, output_csv, top=10):
    """Vicini nel feature space; distanza, non probabilita'."""
    _sklearn()
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    rows=read_csv(table_csv)
    matches=[i for i,r in enumerate(rows) if r['id']==query_id]
    if len(matches)!=1:raise ValueError('ID di riferimento inesistente o duplicato')
    x=feature_matrix(rows)
    z=StandardScaler().fit_transform(SimpleImputer(strategy='median',keep_empty_features=True).fit_transform(x))
    q=matches[0]
    d=np.linalg.norm(z-z[q],axis=1)/np.sqrt(z.shape[1])
    selected=np.argsort(d)
    out=[dict(id=rows[int(i)]['id'],path=rows[int(i)].get('path',''),
              start_s=rows[int(i)].get('start_s',''),distanza_standardizzata=float(d[i]),
              stesso_file=int(rows[int(i)].get('path')==rows[q].get('path')))
         for i in selected if int(i)!=q][:int(top)]
    write_csv(output_csv,['id','path','start_s','distanza_standardizzata','stesso_file'],out)
    return out


def compare_recordings(table_csv, output_csv):
    _sklearn()
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    rows=read_csv(table_csv)
    x=feature_matrix(rows)
    groups=sorted({r.get('group') or r['path'] for r in rows})
    if len(groups)<2:raise ValueError('Servono almeno due registrazioni/gruppi differenti')
    z=StandardScaler().fit_transform(SimpleImputer(strategy='median',keep_empty_features=True).fit_transform(x))
    vectors=np.array([np.mean(z[[i for i,r in enumerate(rows) if (r.get('group') or r['path'])==g]],axis=0)
                      for g in groups])
    dist=cdist(vectors,vectors,'euclidean')/np.sqrt(z.shape[1])
    result=[{'registrazione_a':groups[i],'registrazione_b':groups[j],
             'distanza_acustica':float(dist[i,j])} for i in range(len(groups)) for j in range(i+1,len(groups))]
    write_csv(output_csv,['registrazione_a','registrazione_b','distanza_acustica'],result)
    return result


def _model_data(rows,require_labels=True):
    x=feature_matrix(rows);labels=[(r.get('label') or '').strip() for r in rows]
    groups=[(r.get('group') or r.get('path') or '') for r in rows]
    if require_labels and any(not l for l in labels):
        raise ValueError('Classi non annotate: completa la colonna label senza inventare specie')
    if require_labels and len(set(labels))<2:
        raise ValueError('Per classificare servono almeno due classi annotate')
    if require_labels and any(not g for g in groups):
        raise ValueError('Colonna group o path necessaria per separare le registrazioni')
    # Stesso file/audio in gruppi diversi -> fuga di informazione nel test.
    by_audio={}
    for row, group in zip(rows,groups):
        identity=row.get('source_sha256') or row.get('path')
        if identity in by_audio and by_audio[identity]!=group:
            raise ValueError('Suddivisione non valida: lo stesso audio appare in gruppi differenti')
        by_audio[identity]=group
    return x,np.array(labels),np.array(groups)


def _train_pipe():
    _sklearn()
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),
                         LogisticRegression(max_iter=1500,class_weight='balanced',random_state=20261031))


def train_classifier(table_csv, output_dir):
    _sklearn()
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import confusion_matrix,classification_report,balanced_accuracy_score,f1_score
    rows=read_csv(table_csv);x,y,groups=_model_data(rows)
    # Un solo file per classe non puo' essere convalidato. Niente test su frames correlati.
    counts={name:len(set(groups[y==name])) for name in set(y)}
    if min(counts.values())<2:
        raise ValueError('Validazione impossibile: servono almeno 2 registrazioni distinte per classe; nessuna accuracy inventata')
    n_splits=min(3,min(counts.values()))
    cv=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=20261031)
    truth=[];predictions=[];fold_rows=[];predictions_by_group=[]
    for fold,(train,test) in enumerate(cv.split(x,y,groups),1):
        if len(set(y[train]))<len(set(y)):
            raise ValueError(f'Fold {fold}: una classe manca nell addestramento; servono piu registrazioni')
        if set(groups[train])&set(groups[test]):raise AssertionError('Leakage tra registrazioni')
        model=_train_pipe().fit(x[train],y[train])
        guess=model.predict(x[test])
        for i,p in zip(test,guess):
            fold_rows.append(dict(id=rows[int(i)]['id'],fold=fold,group=groups[i],vero=y[i],predetto=p))
        truth.extend(y[test]);predictions.extend(guess);predictions_by_group.extend(groups[test])
    all_classes=sorted(set(y))
    cm=confusion_matrix(truth,predictions,labels=all_classes).tolist()
    macro_f1=float(f1_score(truth,predictions,average='macro',zero_division=0))
    bal=float(balanced_accuracy_score(truth,predictions))
    # Bootstrap per REGISTRAZIONI delle predizioni out-of-fold.
    # Intervalli descrittivi; non indipendenti su eventi e non prova esterna.
    rng=np.random.default_rng(20261031)
    oo_truth=np.asarray(truth);oo_pred=np.asarray(predictions)
    oo_group=np.asarray(predictions_by_group)
    unique_groups=np.unique(oo_group)
    group_scores=[]
    if len(unique_groups)>=5:
        for _ in range(300):
            picks=rng.choice(unique_groups,size=len(unique_groups),replace=True)
            ids=np.concatenate([np.flatnonzero(oo_group==g) for g in picks])
            group_scores.append(float(f1_score(oo_truth[ids],oo_pred[ids],
                                                labels=all_classes,average='macro',zero_division=0)))
    macro_ci=([float(np.percentile(group_scores,2.5)),float(np.percentile(group_scores,97.5))]
              if group_scores else None)
    model=_train_pipe().fit(x,y)
    imputer=model.named_steps['simpleimputer'];scaler=model.named_steps['standardscaler']
    classifier=model.named_steps['logisticregression']
    # JSON numerico, non pickle/joblib (evita esecuzione di codice caricando modelli esterni).
    blob=dict(format='bioacustica-pro-ml-safejson-v1',version=VERSION_ML,
              features=FEATURE_NAMES,classes=list(map(str,classifier.classes_)),
              imputer_medians=[float(v) for v in imputer.statistics_],
              scaler_mean=[float(v) for v in scaler.mean_],
              scaler_scale=[float(v) for v in scaler.scale_],
              coefficients=classifier.coef_.tolist(),intercepts=classifier.intercept_.tolist(),
              decision_threshold=0.75,
              note='Punteggi NON calibrati; threshold fisso 0.75. Modello da valutare su nuove registrazioni indipendenti.',
              trained_groups=int(len(set(groups))),trained_events=len(rows))
    from open_set_5610 import evaluate
    gate, open_report=evaluate(x,y,groups,_train_pipe)
    if gate is not None:
        blob['open_set']=gate
        blob['note'] += ' Gate operativo sperimentale, valutato su gruppi tenuti fuori dal fit e dalla calibrazione.'
    else:
        blob['note'] += ' Open-set non valutabile: soglia storica, non validata.'
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'modello_classificatore.json',blob)
    write_json(out/'validazione_ml.json',dict(groups_by_class=counts,grouped_folds=n_splits,
              tested_events=len(truth),balanced_accuracy=bal,macro_f1=macro_f1,macro_f1_bootstrap_group_ci_95=macro_ci,
              confusion_matrix=cm,classes=all_classes,
              note='CV raggruppata per registrazione, non test esterno definitivo; tuning non eseguito sui test fold'))
    write_json(out/'validazione_open_set.json',open_report)
    write_csv(out/'predizioni_cv.csv',['id','fold','group','vero','predetto'],fold_rows)
    (out/'rapporto_ml.txt').write_text(
        f'APPRENDIMENTO SUPERVISIONATO\nClassi annotate: {all_classes}\n'
        f'Gruppi indipendenti indicati: {len(set(groups))}\nFold: {n_splits}\n'
        f'Balanced accuracy CV: {bal:.3f}\nMacro F1 CV: {macro_f1:.3f}\n'
        f'Intervallo bootstrap a gruppi (descrittivo): {macro_ci}\n'
        f'Validazione del gate operativo: {open_report}\n'
        'ATTENZIONE: i punteggi predittivi non sono probabilita calibrate; nessuna identificazione certa di specie.\n',
        encoding='utf-8')
    return blob


def predict_classifier(model_file,table_csv,output_csv,threshold=None):
    # Solo JSON numerico controllato, non codice serializzato.
    blob=json.loads(Path(model_file).read_text(encoding='utf-8'))
    if blob.get('format')!='bioacustica-pro-ml-safejson-v1':
        raise ValueError('Formato modello non riconosciuto')
    names=blob['features'];classes=blob['classes']
    if not isinstance(classes,list) or len(classes)<2 or any(not isinstance(c,str) or not c.strip() for c in classes) or len(set(classes))!=len(classes): raise ValueError('Classi modello non valide')
    if len(names)!=len(FEATURE_NAMES) or names!=FEATURE_NAMES:
        raise ValueError('Modello incompatibile con le caratteristiche correnti')
    rows=read_csv(table_csv)
    x=feature_matrix(rows,names)
    gate=blob.get('open_set')
    if gate is not None:
        from open_set_5610 import gate_scores, refused
        if not isinstance(gate,dict): raise ValueError('Gate open-set non valido')
        try:
            proba,distances=gate_scores(x,classes,gate)
            reject=refused(proba,distances,gate,threshold)
        except (KeyError,TypeError,OverflowError) as e:
            raise ValueError('Parametri open-set non validi') from e
    else:
        median=np.asarray(blob['imputer_medians'],float)
        center=np.asarray(blob['scaler_mean'],float)
        scale=np.asarray(blob['scaler_scale'],float)
        coef=np.asarray(blob['coefficients'],float)
        intercept=np.asarray(blob['intercepts'],float)
        if median.shape!=(x.shape[1],) or center.shape!=median.shape or scale.shape!=median.shape or coef.ndim!=2 or coef.shape[1]!=x.shape[1] or intercept.ndim!=1 or intercept.shape[0]!=coef.shape[0] or not (coef.shape[0]==len(classes) or (len(classes)==2 and coef.shape[0]==1)):
            raise ValueError('Dimensioni non valide del modello')
        if not all(np.isfinite(a).all() for a in (median,center,scale,coef,intercept)) or np.any(scale<=0):
            raise ValueError('Parametri non finiti nel modello')
        z=(np.where(np.isfinite(x),x,median)-center)/scale
        score=z@coef.T+intercept
        if not np.isfinite(z).all() or not np.isfinite(score).all(): raise ValueError('Overflow numerico nel modello')
        if len(classes)==2 and score.shape[1]==1:
            positive=1/(1+np.exp(-np.clip(score[:,0],-80,80)))
            proba=np.column_stack((1-positive,positive))
        else:
            score=score-np.max(score,axis=1,keepdims=True)
            exp=np.exp(np.clip(score,-80,80))
            proba=exp/np.sum(exp,axis=1,keepdims=True)
        limit=float(blob.get('decision_threshold',.75) if threshold is None else threshold)
        if not .5<=limit<1:raise ValueError('Soglia valida nell intervallo [0.5,1)')
        distances=None
        reject=proba.max(1)<limit
    result=[]
    for i,(r,pr) in enumerate(zip(rows,proba)):
        idx=int(np.argmax(pr));maxv=float(pr[idx]);decision=classes[idx] if not reject[i] else 'sconosciuto'
        result.append(dict(id=r['id'],path=r.get('path',''),start_s=r.get('start_s',''),
                           classe_proposta=decision,score_non_calibrato=round(maxv,6),
                           classe_migliore=classes[idx],stato='ipotesi_non_validata', metodo='open_set_sperimentale' if gate is not None else 'soglia_storica', distanza_open_set='' if distances is None else float(distances[i]),
                           punteggi_json=json.dumps(dict(zip(classes,[round(float(v),6) for v in pr])))))
    write_csv(output_csv,list(result[0]),result)
    return result


def active_learning(predictions_csv,output_csv,limit=30):
    rows=read_csv(predictions_csv)
    ranked=sorted(rows,key=lambda r:float(r.get('score_non_calibrato') or 0))
    output=[dict(id=r['id'],path=r.get('path',''),start_s=r.get('start_s',''),
                 predizione_preliminare=r.get('classe_migliore',''),
                 score_non_calibrato=r.get('score_non_calibrato',''),
                 etichetta_umana='',confermato_da='',note='')
            for r in ranked[:limit]]
    write_csv(output_csv,list(output[0]),output)
    return output


def apply_manual_labels(table_csv,review_csv,output_csv):
    original=read_csv(table_csv);reviews=read_csv(review_csv)
    accepted={}
    for r in reviews:
        label=(r.get('etichetta_umana') or '').strip()
        if label:
            if r['id'] in accepted:raise ValueError('Etichette duplicate per ID')
            accepted[r['id']]=label
    known={r['id'] for r in original}
    if set(accepted)-known:raise ValueError('Il file annotazioni contiene ID sconosciuti')
    for r in original:
        if r['id'] in accepted:r['label']=accepted[r['id']]
    write_csv(output_csv,list(original[0]),original)
    return len(accepted)


def sequences(table_csv,output_dir):
    """Descrive tempi tra eventi e pattern di etichette; senza interpretazione comportamentale."""
    rows=read_csv(table_csv)
    grouped=defaultdict(list)
    for r in rows:
        grouped[r.get('group') or r.get('path')].append(r)
    event_rows=[];patterns=Counter()
    for group,items in grouped.items():
        items.sort(key=lambda r:float(r.get('start_s') or 0))
        prev=None
        for r in items:
            start=float(r.get('start_s') or 0)
            label=(r.get('label') or '').strip()
            gap=start-float(prev.get('end_s') or prev.get('start_s') or 0) if prev else None
            event_rows.append(dict(group=group,id=r['id'],start_s=start,
                                   interval_from_previous_end_s='' if gap is None else round(gap,5),
                                   label=label))
            if prev and label and (prev.get('label') or '').strip():
                patterns[(prev['label'],label)]+=1
            prev=r
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'sequenze_temporali.csv',['group','id','start_s','interval_from_previous_end_s','label'],event_rows)
    write_csv(out/'transizioni_annotate.csv',['classe_a','classe_b','conteggio'],
              [{'classe_a':a,'classe_b':b,'conteggio':n} for (a,b),n in sorted(patterns.items())])
    # Ritmi non etichettati: calcolati sugli eventi disponibili, senza dedurre significati biologici.
    import statistics
    rhythms=[]
    for group,items in grouped.items():
        ordered=sorted(items,key=lambda r:float(r.get('start_s') or 0))
        starts=[float(r.get('start_s') or 0) for r in ordered]
        gaps=[b-a for a,b in zip(starts,starts[1:]) if b>=a]
        if gaps:
            median=statistics.median(gaps)
            mad=statistics.median(abs(g-median) for g in gaps)
            rhythms.append({'group':group,'eventi':len(ordered),'intervalli':len(gaps),
                            'intervallo_mediano_s':round(median,6),'variabilita_mad_s':round(mad,6),
                            'possibile_ritmicita':bool(len(gaps)>=3 and median>0 and mad/median<=0.2)})
        else:
            rhythms.append({'group':group,'eventi':len(ordered),'intervalli':0,
                            'intervallo_mediano_s':'','variabilita_mad_s':'','possibile_ritmicita':False})
    write_csv(out/'ritmi_non_etichettati.csv',
              ['group','eventi','intervalli','intervallo_mediano_s','variabilita_mad_s','possibile_ritmicita'],rhythms)
    (out/'rapporto_sequenze.txt').write_text(
        f'ANALISI SEQUENZE\nRegistrazioni: {len(grouped)}\nEventi: {len(rows)}\n'
        f'Transizioni etichettate: {sum(patterns.values())}\n'
        'Ritmi esplorativi senza etichette: ritmi_non_etichettati.csv; non dimostrano comunicazione.\n'
        'La ripetizione statistica di una successione NON dimostra comunicazione o significato.\n',encoding='utf-8')
    return event_rows


def soundscape(audio_path,output_dir,window_s=10.,channel=1):
    """Indice descrittivo: entropia/occupazione; NON indice di biodiversita' validato."""
    audio_path=Path(audio_path).expanduser().resolve(strict=True)
    with sf.SoundFile(audio_path) as info:
        fs=info.samplerate
        maxlen=max(int(window_s*fs),1)
        if info.channels < channel:raise ValueError('Canale non disponibile')
        rows=[];idx=0
        while True:
            xx=info.read(maxlen,dtype='float64',always_2d=True)
            if len(xx)<max(256,int(.1*fs)):break
            x=xx[:,channel-1]
            feat=_features(x,fs)
            rows.append(dict(finestra=idx+1,inizio_s=round(idx*window_s,3),durata_s=round(len(x)/fs,3),
                        entropia_spettrale=feat['spectral_entropy'],flatness=feat['spectral_flatness'],
                        rms_dbfs=feat['rms_dbfs'],centroide_hz=feat['spectral_centroid_hz'],
                        flusso_spettrale=feat['spectral_flux']))
            idx+=1
            if idx>=10000:break
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('Audio troppo corto')
    write_csv(out/'finestre_paesaggio_sonoro.csv',list(rows[0]),rows)
    (out/'rapporto_paesaggio_sonoro.txt').write_text(
        f'PAESAGGIO SONORO DESCRITTIVO\nFile: {audio_path.name}\nFinestre: {len(rows)}\n'
        f'Entropia spettrale mediana: {float(np.median([r["entropia_spettrale"] for r in rows])):.4f}\n'
        'Non misura il numero di specie o la biodiversita senza validazione e controllo antropogenico.\n',encoding='utf-8')
    return rows


def localize_two_channels(wav_path,distance_m,speed_m_s,output_dir,start_s=0.,duration_s=1.):
    """Stima ritardo e angolo rispetto alla BASE a due idrofoni sincronizzati.

    Due soli sensori non localizzano una posizione 3D e restano ambiguita' geometriche.
    """
    path=Path(wav_path).expanduser().resolve(strict=True)
    with sf.SoundFile(path) as info:
        if info.channels<2:raise ValueError('Servono almeno 2 canali sincronizzati dello stesso dispositivo')
        fs=info.samplerate
        start=int(float(start_s)*fs);length=int(float(duration_s)*fs)
        if start<0 or length<256 or start+length>len(info):raise ValueError('Intervallo non valido')
        info.seek(start);data=info.read(length,dtype='float64',always_2d=True)[:,:2]
    if distance_m<=0 or not 1300<=speed_m_s<=1700:
        raise ValueError('Distanza > 0 e velocita acqua 1300-1700 m/s richieste e documentate')
    a=data[:,0]-np.mean(data[:,0]);b=data[:,1]-np.mean(data[:,1])
    nfft=1<<int(np.ceil(np.log2(2*len(a))))
    A=np.fft.rfft(a,n=nfft);B=np.fft.rfft(b,n=nfft)
    phat=A*np.conj(B)
    phat/=np.maximum(np.abs(phat),1e-12)
    corr=np.fft.irfft(phat,n=nfft)
    max_shift=min(nfft//2,int(np.ceil(fs*distance_m/speed_m_s))+1)
    shifts=np.arange(-max_shift,max_shift+1)
    values=corr[shifts % nfft]
    shift=int(shifts[int(np.argmax(np.abs(values)))])
    lag_s=shift/fs
    physical_max=distance_m/speed_m_s
    feasible=abs(lag_s)<=physical_max+1/fs
    cos_theta=np.clip(lag_s/physical_max,-1,1)
    angle=float(np.degrees(np.arccos(cos_theta)))
    result=dict(ritardo_s=lag_s,ritardo_campioni=shift,frequenza_hz=fs,
                distanza_idrofoni_m=distance_m,velocita_suono_m_s=speed_m_s,
                angolo_dalla_base_gradi=angle,ritardo_fisicamente_compatibile=bool(feasible),
                limitazioni='Serve sincronizzazione e geometria nota. Ambiguita su due sensori, riverbero e rumore non risolti. Non e posizione geografica.')
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'ritardo_geometria.json',result)
    (out/'rapporto_localizzazione.txt').write_text(
        f'GCC-PHAT A DUE IDROFONI\nRitardo stimato: {lag_s:.8f} s\n'
        f'Angolo assoluto rispetto alla base: {angle:.2f} gradi (convenzione dipendente da ordine canali).\n'
        +result['limitazioni']+'\n',encoding='utf-8')
    return result


def sonify_feature_sequence(table_csv,output_wav,feature='spectral_centroid_hz'):
    """Trasforma caratteristiche numeriche in toni originali: NON riproduce suoni animali."""
    rows=read_csv(table_csv)
    valid=[]
    for row in rows:
        try:
            v=float(row[feature])
            if np.isfinite(v):valid.append((row['id'],v))
        except (KeyError,ValueError,TypeError):continue
    if not valid:raise ValueError('Nessuna caratteristica valida per la sonificazione')
    arr=np.array([v for _,v in valid]); low,high=np.quantile(arr,[.05,.95])
    if high-low<1e-10:high=low+1
    fs=16000;tones=[];legend=[]
    for id_,value in valid:
        fraction=float(np.clip((value-low)/(high-low),0,1))
        f=220*2**(fraction*2.5)
        t=np.arange(int(.13*fs))/fs
        env=np.minimum(1,t/.015)*np.minimum(1,(.13-t)/.015)
        tones.append(.15*np.sin(2*np.pi*f*t)*np.clip(env,0,1))
        tones.append(np.zeros(int(.055*fs)))
        legend.append(dict(id=id_,value=value,sonified_hz=round(f,2)))
    output_wav=Path(output_wav);output_wav.parent.mkdir(parents=True,exist_ok=True)
    sf.write(output_wav,np.concatenate(tones),fs)
    write_csv(output_wav.with_suffix('.legenda.csv'),['id','value','sonified_hz'],legend)
    return output_wav


def import_embeddings(feature_csv,embeddings_npy,output_csv,ids_csv):
    """Collega embeddings esterni solo se il produttore fornisce ID e provenienza.

    Non rietichetta modelli neurali come 'Perch' senza un modello realmente disponibile.
    """
    rows=read_csv(feature_csv);ids=read_csv(ids_csv)
    emb=np.load(embeddings_npy,allow_pickle=False)
    if emb.ndim!=2 or len(ids)!=len(emb) or not np.isfinite(emb).all():
        raise ValueError('Embeddings non validi o non allineati agli ID')
    by_id={r['id']:emb[i] for i,r in enumerate(ids)}
    if len(by_id)!=len(ids) or set(by_id)!={r['id'] for r in rows}:
        raise ValueError('ID embeddings diversi dagli eventi o duplicati')
    fields=['id']+[f'emb_{i:04d}' for i in range(emb.shape[1])]
    write_csv(output_csv,fields,[{'id':r['id'],**{f'emb_{i:04d}':float(v) for i,v in enumerate(by_id[r['id']])}} for r in rows])
    return emb.shape


def summarize_dataset(table_csv,out_dir):
    rows=read_csv(table_csv); out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    classes=Counter(r.get('label','') for r in rows)
    groups=len(set(r.get('group') or r.get('path') for r in rows))
    lines=['PANORAMICA DATASET',f'Eventi: {len(rows)}',f'Registrazioni/gruppi: {groups}',
           f'Etichette: {dict(classes)}',
           'Etichette vuote = dati NON etichettati. Nessuna inferenza automatica di specie.',
           'Alta frequenza assente nei file a campionamento basso = non misurata, non assente.']
    (out/'panoramica_dataset.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return lines


def self_test():
    fs=16000;t=np.arange(fs)/fs
    tone=.4*np.sin(2*np.pi*320*t)
    f=_features(tone,fs)
    assert 310<f['peak_frequency_hz']<330
    assert abs(f['rms_dbfs']-20*np.log10(.4/np.sqrt(2)))<.6
    assert f['high_freq_6000_20000'] is None
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'test.wav';sf.write(p,tone,fs)
        rows,issues=index_audio(p,Path(d)/'index.csv')
        assert len(rows)==1 and rows[0]['label']=='' and not issues
        sequences(Path(d)/'index.csv',Path(d)/'sequences')
        soundscape(p,Path(d)/'soundscape')
        sonify_feature_sequence(Path(d)/'index.csv',Path(d)/'tones.wav')
        assert (Path(d)/'tones.wav').is_file()
    print('TEST ML BASE SUPERATI: estrazione, frequenza, audio, sequenze, paesaggio sonoro, sonificazione.')
    return True



def relink_index(table_csv,search_root,output_csv,max_files=5000):
    """Ritrova i file dopo cambio computer, verificando sempre SHA-256."""
    rows=read_csv(table_csv)
    root=Path(search_root).expanduser().resolve(strict=True)
    if not root.is_dir():raise ValueError('La cartella di ricerca non esiste')
    extensions={'.wav','.flac','.ogg','.aif','.aiff'}
    candidates=[]
    for p in root.rglob('*'):
        if p.is_file() and p.suffix.lower() in extensions:
            candidates.append(p)
            if len(candidates)>max_files:
                raise ValueError('Troppi file: seleziona una cartella piu piccola per la ricerca')
    by_name=defaultdict(list)
    for p in candidates:by_name[p.name].append(p)
    cache={}
    updated=0
    for r in rows:
        existing=Path(r.get('path','')).expanduser()
        digest=r.get('source_sha256','')
        if existing.is_file() and digest:
            h=hashlib.sha256()
            with existing.open('rb') as stream:
                for block in iter(lambda:stream.read(1048576),b''):
                    h.update(block)
            if h.hexdigest()==digest:
                continue
        if not digest:
            raise ValueError('Impossibile recuperare percorso mancante senza hash del file originale')
        matches=by_name.get(existing.name,[])
        if not matches:matches=candidates
        found=None
        for path in matches:
            if str(path) not in cache:
                h=hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda:stream.read(1048576),b''):
                        h.update(block)
                cache[str(path)]=h.hexdigest()
            if cache[str(path)]==digest:
                found=path
                break
        if found is None:raise FileNotFoundError('Audio non trovato con SHA-256 verificato: '+existing.name)
        r['path']=str(found)
        updated+=1
    write_csv(output_csv,list(rows[0]),rows)
    return updated

def clustering_density(table_csv, output_dir, method='dbscan', eps=2.0, min_samples=3):
    """Clustering di densità esplorativo; -1 significa rumore/non assegnato."""
    _sklearn()
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import DBSCAN
    rows=read_csv(table_csv)
    if len(rows)<4:raise ValueError('Servono almeno quattro eventi')
    x=StandardScaler().fit_transform(SimpleImputer(strategy='median',keep_empty_features=True).fit_transform(feature_matrix(rows)))
    if method=='dbscan':
        if not np.isfinite(eps) or eps<=0 or min_samples<2:raise ValueError('Parametri DBSCAN non validi')
        labels=DBSCAN(eps=eps,min_samples=min_samples).fit_predict(x)
    elif method=='hdbscan':
        try:from sklearn.cluster import HDBSCAN
        except ImportError as exc:raise RuntimeError('HDBSCAN richiede scikit-learn recente (>=1.3)') from exc
        labels=HDBSCAN(min_cluster_size=max(2,min_samples)).fit_predict(x)
    else:raise ValueError('Metodo non valido')
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    data=[{'id':r.get('id',str(i)),'path':r.get('path',''),'cluster':('non_assegnato' if lab==-1 else f'gruppo_{lab+1}')} for i,(r,lab) in enumerate(zip(rows,labels))]
    write_csv(out/'gruppi_acustici.csv',list(data[0]),data)
    write_json(out/'clustering_parametri.json',{'algorithm':method,'eps':eps if method=='dbscan' else None,'min_samples':min_samples,'non_assegnati':int(sum(labels==-1)),'warning':'Gruppi esplorativi: non identificano specie'})
    (out/'rapporto_gruppi.txt').write_text(f'{method.upper()}: {len(rows)} eventi, {len(set(labels)-{-1})} gruppi, {int(sum(labels==-1))} non assegnati. Nessuna identificazione biologica.\n',encoding='utf-8')
    return data
