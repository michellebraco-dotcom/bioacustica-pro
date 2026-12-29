#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bioacustica Pro 4.0: strumenti accessibili di ricerca. Solo analisi esplorative;
non identifica specie, individualita' o sorgenti biologiche senza verifica esterna.
Non modifica file audio originali. Python, NumPy, SciPy, SoundFile.
"""
from __future__ import annotations
import csv, json, hashlib, math, os, re, time, tempfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal, stats

ANNOT_COLUMNS=['file','start_s','end_s','label','confidence','reviewer','notes']

def _outfolder(path):
    p=Path(path).expanduser();p.mkdir(parents=True,exist_ok=True);return p

def _stamp(): return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')

def _json(path, obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)

def _csv(path,headers,rows):
    """Scrive il CSV completo prima di sostituire quello precedente."""
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',newline='',dir=p.parent,
                                         prefix='.bioacustica_',suffix='.tmp',delete=False) as f:
            tmp=Path(f.name)
            w=csv.DictWriter(f,fieldnames=headers,extrasaction='ignore');w.writeheader();w.writerows(rows)
        os.replace(tmp,p)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    return p

def _read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def _digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def _finite(value):
    v=float(value)
    if not np.isfinite(v):raise ValueError('Valore non finito')
    return v

def annotation_action(csv_path, action='list', *, audio=None, start=None,end=None,label='',confidence='',reviewer='',notes='',index=None, out_dir=None):
    """Annotazione manuale con convalida. Add/update/delete conservano uno storico JSONL."""
    dest=Path(csv_path).expanduser();rows=_read(dest) if dest.exists() else []
    if action=='list':return rows
    if action not in {'add','update','delete','export-raven'}:raise ValueError('Azione sconosciuta')
    if action=='export-raven':
        output=Path(out_dir or dest.with_name(dest.stem+'_Raven.txt'))
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(['Selection','View','Channel','Begin Time (s)','End Time (s)','Low Freq (Hz)','High Freq (Hz)','Annotation'])
            for i,r in enumerate(rows,1):w.writerow([i,'Spectrogram 1','1',r['start_s'],r['end_s'],'','',''+r.get('label','')])
        return str(output)
    if action in {'update','delete'}:
        if index is None or not 1<=int(index)<=len(rows):raise ValueError('Indice annotazione inesistente')
        previous=dict(rows[int(index)-1])
    else:previous=None
    if action!='delete':
        source=Path(audio or (previous or {}).get('file','')).expanduser()
        if not source.is_file():raise ValueError('Audio annotato non trovato')
        info=sf.info(str(source))
        a=_finite(start if start is not None else (previous or {}).get('start_s',0))
        b=_finite(end if end is not None else (previous or {}).get('end_s',info.duration))
        if not 0<=a<b<=info.duration:raise ValueError('Intervallo fuori dall\'audio')
        tag=(label if label else (previous or {}).get('label','')).strip()
        if not tag:raise ValueError('Etichetta obbligatoria; puo essere incerto o sconosciuto')
        row=dict(file=str(source.resolve()),start_s=f'{a:.6f}',end_s=f'{b:.6f}',label=tag,
                 confidence=str(confidence if confidence!='' else (previous or {}).get('confidence','')),
                 reviewer=str(reviewer if reviewer else (previous or {}).get('reviewer','')),
                 notes=str(notes if notes else (previous or {}).get('notes','')))
        if action=='add':rows.append(row)
        else:rows[int(index)-1]=row
    else:rows.pop(int(index)-1)
    _csv(dest,ANNOT_COLUMNS,rows)
    audit=dest.with_suffix('.audit.jsonl')
    with audit.open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),action=action,index=index,before=previous,
                                after=None if action=='delete' else row),ensure_ascii=False)+'\n')
    return rows

def _energy_events(x,fs,offset_s=0.0,threshold_db=8.0,min_duration_s=.04,hop_s=.01):
    hop=max(1,round(fs*hop_s));win=max(16,round(fs*.025));
    if len(x)<win:return []
    starts=np.arange(0,len(x)-win+1,hop)
    # Somme cumulative: O(N) invece di una nuova media su ogni finestra.
    # Prefix integrals restano validi con sovrapposizione e durata variabile.
    squared=np.square(np.asarray(x,dtype=np.float64))
    integral=np.empty(len(squared)+1,dtype=np.float64)
    integral[0]=0.
    np.cumsum(squared,out=integral[1:])
    energy=np.maximum(0.,(integral[starts+win]-integral[starts])/win)
    edb=10*np.log10(np.maximum(energy,1e-16))
    base=float(np.percentile(edb,20));active=edb>base+threshold_db
    chunks=[];begin=None
    for i in range(len(active)+1):
        on=i<len(active) and bool(active[i])
        if on and begin is None:begin=i
        if not on and begin is not None:
            a=float(starts[begin]/fs+offset_s);b=float((starts[i-1]+win)/fs+offset_s)
            if b-a>=min_duration_s:chunks.append(dict(start_s=a,end_s=b,peak_db_over_reference=float(np.max(edb[begin:i])-base)))
            begin=None
    return chunks

def stream_detect(path,out_dir,block_s=30.0,overlap_s=.25,threshold_db=8.0,min_duration_s=.04,resume=True,max_blocks=None):
    # Validazione preliminare identica all'implementazione, per non creare
    # cartelle o lock se i parametri sono invalidi.
    _p=Path(path).expanduser().resolve(strict=True)
    if not np.isfinite([block_s,overlap_s,threshold_db,min_duration_s]).all():
        raise ValueError('Parametri dello streaming non finiti')
    if threshold_db<=0 or min_duration_s<=0:
        raise ValueError('Soglia e durata minima devono essere positive')
    if not .05<=overlap_s<block_s/3:raise ValueError('Overlap deve essere positivo e inferiore a un terzo del blocco')
    if not .5<=block_s<=3600:raise ValueError('Blocco deve essere compreso fra 0.5 e 3600 s')
    from protezioni_5610 import blocco_esclusivo, verifica_spazio, stima_byte_stream
    dest=Path(out_dir).expanduser().resolve(); dest.mkdir(parents=True,exist_ok=True)
    info=sf.info(str(_p)); total=int(math.ceil(info.frames/int(round(block_s*int(info.samplerate)))))
    verifica_spazio(dest, stima_byte_stream(total), descrizione='analisi a blocchi')
    with blocco_esclusivo(dest/'.stream.lock', descrizione=f'analisi a blocchi {dest}'):
        return _stream_detect_impl(path,out_dir,block_s=block_s,overlap_s=overlap_s,
            threshold_db=threshold_db,min_duration_s=min_duration_s,resume=resume,max_blocks=max_blocks)

def _stream_detect_impl(path,out_dir,block_s=30.0,overlap_s=.25,threshold_db=8.0,min_duration_s=.04,resume=True,max_blocks=None):
    """Elabora audio arbitrariamente lungo a blocchi; ripresa robusta con hash e checkpoint.
    Salva eventi parziali di ogni blocco e un unico CSV finale deduplicato.
    """
    path=Path(path).expanduser().resolve(strict=True)
    if not np.isfinite([block_s,overlap_s,threshold_db,min_duration_s]).all():
        raise ValueError('Parametri dello streaming non finiti')
    if threshold_db<=0 or min_duration_s<=0:
        raise ValueError('Soglia e durata minima devono essere positive')
    info=sf.info(str(path));fs=int(info.samplerate)
    # Non crea alcuna cartella se i parametri iniziali sono invalidi.
    if not .05<=overlap_s<block_s/3:raise ValueError('Overlap deve essere positivo e inferiore a un terzo del blocco')
    if not .5<=block_s<=3600:raise ValueError('Blocco deve essere compreso fra 0.5 e 3600 s')
    dest=_outfolder(out_dir)
    digest=_digest(path)
    config=dict(source=str(path),sha256=digest,samplerate=fs,frames=info.frames,channel=1,block_s=block_s,overlap_s=overlap_s,threshold_db=threshold_db,min_duration_s=min_duration_s)
    params=dest/'stream_config.json';status=dest/'stream_checkpoint.json'
    existing=json.loads(params.read_text(encoding='utf-8')) if params.exists() else None
    if existing is not None and existing!=config:raise ValueError('Configurazione diversa da progetto precedente: usa nuova cartella')
    _json(params,config)
    step=int(round(block_s*fs));overlap=int(round(overlap_s*fs));start_index=0
    if resume and status.exists():start_index=int(json.loads(status.read_text(encoding='utf-8')).get('next_block',0))
    elif status.exists():raise ValueError('Per ricominciare usa una nuova cartella, senza sovrascrivere i dati')
    total=int(math.ceil(info.frames/step));processed=0
    with sf.SoundFile(str(path)) as f:
        for i in range(start_index,total):
            if max_blocks is not None and processed>=max_blocks:break
            lo=max(0,i*step-overlap);hi=min(info.frames,(i+1)*step+overlap)
            f.seek(lo);raw=f.read(hi-lo,dtype='float64',always_2d=True)[:,0]
            events=_energy_events(raw,fs,lo/fs,threshold_db,min_duration_s)
            # Centro dell'evento deve ricadere nel blocco principale; evita doppioni tra blocchi
            begin=i*step/fs;finish=min(info.frames,(i+1)*step)/fs
            filtered=[dict(block=i,**ev) for ev in events if begin <=(ev['start_s']+ev['end_s'])/2<finish]
            _csv(dest/f'block_{i:06d}.csv',['block','start_s','end_s','peak_db_over_reference'],filtered)
            _json(status,dict(next_block=i+1,total_blocks=total,complete=(i+1==total),timestamp_utc=datetime.now(timezone.utc).isoformat()))
            processed+=1
    all_rows=[]
    for i in range(total):
        p=dest/f'block_{i:06d}.csv'
        if p.exists():all_rows.extend(_read(p))
    all_rows.sort(key=lambda r:float(r['start_s']))
    _csv(dest/'eventi_stream.csv',['block','start_s','end_s','peak_db_over_reference'],all_rows)
    done=bool(status.exists() and json.loads(status.read_text())['complete'])
    report=f'ANALISI A BLOCCHI\nFile: {path.name}\nBlocchi elaborati: {sum((dest/f"block_{i:06d}.csv").exists() for i in range(total))}/{total}\nEventi candidati: {len(all_rows)}\nCompletata: {done}\nMetodo euristico, soglie ricalcolate per blocco; nessuna classificazione biologica.\n'
    if not done:
        from protezioni_5610 import diagnostica_interruzione
        report += diagnostica_interruzione('STREAM_RIPRENDIBILE', percorso=dest,
            stato=f'{sum((dest/f"block_{i:06d}.csv").exists() for i in range(total))} blocchi su {total}')['testo'] + '\n'
    (dest/'rapporto_stream.txt').write_text(report,encoding='utf-8')
    return dict(complete=done,total_blocks=total,events=len(all_rows),output=str(dest))

def _spectral_profile(y,fs,win_ms=24.,hop_ms=8.,bins=64):
    n=max(64,min(len(y),round(fs*win_ms/1000)));hop=max(1,round(fs*hop_ms/1000))
    if len(y)<n:return np.empty((bins,0))
    f,t,z=signal.stft(y,fs,nperseg=n,noverlap=n-hop,boundary=None,padded=False)
    power=np.abs(z)**2
    mel=np.geomspace(max(30,fs/n),max(31,fs/2),bins+1)
    features=[]
    for a,b in zip(mel[:-1],mel[1:]):
        mask=(f>=a)&(f<b)
        features.append(np.log10(np.mean(power[mask],axis=0)+1e-14) if np.any(mask) else np.full(len(t),-14.))
    X=np.asarray(features,float)
    X-=X.mean(axis=0,keepdims=True)
    X/=np.linalg.norm(X,axis=0,keepdims=True)+1e-12
    return X

def template_search(reference,target,out_dir,ref_start=0.,ref_end=None,max_seconds=300.,min_score=.45):
    """Confronto di sequenze spettrali normalizzate. Score = similarita', non probabilita."""
    source=Path(reference).resolve(strict=True);target=Path(target).resolve(strict=True)
    with sf.SoundFile(str(source)) as f:
        fs=f.samplerate
        a=round(ref_start*fs);b=round((ref_end or min(len(f)/fs,ref_start+1.0))*fs)
        if b<=a or b-a>10*fs:raise ValueError('Template tra 0 e 10 s, durata positiva')
        f.seek(a);ref=f.read(b-a,dtype='float64',always_2d=True)[:,0]
    with sf.SoundFile(str(target)) as f:
        if f.samplerate!=fs:raise ValueError('Frequenze di campionamento differenti; non eseguo resampling implicito')
        if len(f)/fs>max_seconds:raise ValueError('Registrazione oltre max_seconds: usa un segmento o streaming')
        x=f.read(dtype='float64',always_2d=True)[:,0]
    A=_spectral_profile(ref,fs);B=_spectral_profile(x,fs)
    if A.shape[1]<3 or B.shape[1]<A.shape[1]:raise ValueError('Template o registrazione troppo corti')
    # Somma dei prodotti su tutte le bande e tempi (linear NCC per finestre con norma nota).
    score=np.zeros(B.shape[1]-A.shape[1]+1)
    for band in range(A.shape[0]):
        score+=signal.correlate(B[band],A[band],mode='valid',method='fft')
    score=score/A.shape[1]
    distance=max(1,int(A.shape[1]*.6))
    peaks,_=signal.find_peaks(score,height=min_score,distance=distance)
    if score.size and score[0]>=min_score:peaks=np.unique(np.r_[0,peaks])
    rows=[dict(time_s=round(float(i)*.008,6),end_s=round(float(i+A.shape[1])*.008,6),similarity_score=round(float(score[i]),5)) for i in peaks]
    dest=_outfolder(out_dir)
    _csv(dest/'corrispondenze_template.csv',['time_s','end_s','similarity_score'],rows)
    _json(dest/'parametri_template.json',dict(reference=str(source),target=str(target),sample_rate_hz=fs,ref_start=ref_start,ref_end=ref_end,threshold=min_score,score_type='cosine spectral template, not calibrated probability'))
    (dest/'rapporto_template.txt').write_text(f'Ricerca su spettro normalizzato, non identificazione di specie. Corrispondenze sopra soglia: {len(rows)}. Score massimo: {float(np.max(score)):.3f}.\n',encoding='utf-8')
    return rows

def click_trains(audio_path,out_dir,start_s=0.,duration_s=60.,threshold_mad=6.,min_clicks=3,refractory_ms=2.,max_ici_s=.5):
    """Individua picchi impulsivi, raggruppa in treni; nessuna identificazione biologica."""
    path=Path(audio_path).resolve(strict=True)
    with sf.SoundFile(str(path)) as f:
        fs=f.samplerate;start=round(start_s*fs);n=min(len(f)-start,round(duration_s*fs))
        if n<=0 or n>60*fs:raise ValueError('Selezione max 60 s')
        f.seek(start);x=f.read(n,dtype='float64',always_2d=True)[:,0]
    if len(x)<64:raise ValueError('Audio troppo corto')
    # Envelope by robust RMS, window 1ms, can detect only impulses longer than temporal resolution
    block=max(2,round(fs*.001));env=np.sqrt(np.mean(x[:len(x)//block*block].reshape(-1,block)**2,axis=1))
    med=float(np.median(env));mad=float(np.median(np.abs(env-med)))+1e-10
    threshold=med+threshold_mad*1.4826*mad
    peaks,_=signal.find_peaks(env,height=threshold,distance=max(1,round(refractory_ms)))
    click_times=[start_s+float(i*block/fs) for i in peaks]
    groups=[];current=[]
    for t in click_times:
        if current and t-current[-1]>max_ici_s:
            if len(current)>=min_clicks:groups.append(current)
            current=[]
        current.append(t)
    if len(current)>=min_clicks:groups.append(current)
    dest=_outfolder(out_dir)
    _csv(dest/'click_candidati.csv',['time_s','envelope_rms'],[dict(time_s=f'{t:.6f}',envelope_rms=float(env[int(round((t-start_s)*fs/block))])) for t in click_times])
    summary=[]
    for i,g in enumerate(groups,1):
        ici=np.diff(g)
        summary.append(dict(train_id=i,start_s=g[0],end_s=g[-1],count=len(g),median_ici_s=float(np.median(ici)),rate_hz=float(1/np.median(ici)),ici_cv=float(np.std(ici)/np.mean(ici)) if np.mean(ici)>0 else None))
    _csv(dest/'treni_click.csv',['train_id','start_s','end_s','count','median_ici_s','rate_hz','ici_cv'],summary)
    (dest/'rapporto_click.txt').write_text(f'Picchi impulsivi candidati: {len(peaks)}; treni candidati: {len(groups)}. Envelope RMS a 1 ms; non identifica click di cetacei. Campionamento: {fs} Hz; non permette osservare contenuti sopra {fs/2:g} Hz.\n',encoding='utf-8')
    return summary

def whistle_tracks(audio_path,out_dir,start_s=0.,duration_s=60.,min_hz=200.,max_hz=None,max_jump_hz=300.,min_frames=4):
    """Creste tonali via massimi locali STFT; non identifica firma individuale."""
    path=Path(audio_path).resolve(strict=True)
    with sf.SoundFile(str(path)) as f:
        fs=f.samplerate;start=round(start_s*fs);count=min(len(f)-start,round(duration_s*fs))
        if count<128 or count>60*fs:raise ValueError('Durata fuori intervallo')
        f.seek(start);x=f.read(count,dtype='float64',always_2d=True)[:,0]
    hi=fs/2 if max_hz is None else min(fs/2,float(max_hz));lo=max(20,float(min_hz))
    if hi<=lo:raise ValueError('Banda fischi non valida')
    n=min(len(x),max(128,round(fs*.032)));hop=max(1,round(fs*.008))
    f,t,z=signal.stft(x,fs,nperseg=n,noverlap=n-hop,boundary=None,padded=False)
    db=20*np.log10(np.abs(z)+1e-12);mask=(f>=lo)&(f<=hi)
    fb=f[mask];tracks={};next_id=1
    if len(fb)<3:
        raise ValueError('Banda fischi troppo stretta per la risoluzione del file')
    frame_max=np.max(db[mask,:],axis=0)
    background=float(np.percentile(frame_max,20))
    for i in range(db.shape[1]):
        if frame_max[i]<background+6.:continue
        a=db[mask,i];peaks,props=signal.find_peaks(a,prominence=7.)
        # Scarta picchi piccoli rispetto al massimo di energia del frame e a una soglia assoluta digitale.
        # E una euristica, NON un rilevatore validato di fischi biologici.
        strongest=float(np.max(a)) if len(a) else -np.inf
        picks=sorted((k for k in peaks if a[k]>=strongest-22. and a[k]>=-65.),key=lambda k:a[k],reverse=True)[:5]
        used=set()
        for k in picks:
            hz=float(fb[k]);best=None;cost=float('inf')
            for tid,tr in tracks.items():
                if tid in used or i-tr['last_i']>2:continue
                gap=abs(hz-tr['points'][-1][1])
                if gap<cost and gap<=max_jump_hz:best=tid;cost=gap
            if best is None:
                best=next_id;tracks[best]=dict(last_i=i,points=[]);next_id+=1
            tracks[best]['points'].append((float(start_s+t[i]),hz));tracks[best]['last_i']=i;used.add(best)
    dest=_outfolder(out_dir);points=[];summaries=[]
    for tid,tr in tracks.items():
        if len(tr['points'])<min_frames:continue
        for tt,hz in tr['points']:points.append(dict(track=tid,time_s=tt,frequency_hz=hz))
        tt=np.array([p[0] for p in tr['points']]);ff=np.array([p[1] for p in tr['points']])
        summaries.append(dict(track=tid,start_s=float(tt[0]),end_s=float(tt[-1]),frames=len(ff),median_hz=float(np.median(ff)),slope_hz_s=float(np.polyfit(tt,ff,1)[0])))
    _csv(dest/'punti_fischi.csv',['track','time_s','frequency_hz'],points)
    _csv(dest/'tracce_fischi.csv',['track','start_s','end_s','frames','median_hz','slope_hz_s'],summaries)
    (dest/'rapporto_fischi.txt').write_text(f'Tracce tonali candidate: {len(summaries)}. Intervallo {lo:g}-{hi:g} Hz; nessuna classificazione di specie o individuo.\n',encoding='utf-8')
    return summaries

def group_statistics(table_csv,out_dir,metric='spectral_centroid_hz',group_col='condition',unit_col='recording',repetitions=1200,seed=20261031):
    """Confronto a livello di registrazioni indipendenti. Permutazione e bootstrap stratificato per registrazione."""
    data=_read(table_csv);by={}
    for r in data:
        grp=r.get(group_col,'').strip();unit=r.get(unit_col,'').strip()
        if not grp or not unit or r.get(metric,'') in ('',None):continue
        val=_finite(r[metric]);by.setdefault(grp,{}).setdefault(unit,[]).append(val)
    if len(by)!=2:raise ValueError('Servono due condizioni con registrazioni indipendenti')
    g1,g2=sorted(by)
    v1=np.array([np.mean(values) for values in by[g1].values()]);v2=np.array([np.mean(values) for values in by[g2].values()])
    if len(v1)<3 or len(v2)<3:raise ValueError('Servono almeno 3 registrazioni indipendenti per condizione')
    if set(by[g1])&set(by[g2]):raise ValueError('La stessa registrazione compare in entrambe le condizioni')
    rng=np.random.default_rng(seed);observed=float(np.mean(v2)-np.mean(v1));combined=np.r_[v1,v2];n=len(v1)
    perms=np.empty(repetitions);boots=np.empty(repetitions)
    for i in range(repetitions):
        a=rng.permutation(combined);perms[i]=np.mean(a[n:])-np.mean(a[:n]);boots[i]=np.mean(rng.choice(v2,len(v2),replace=True))-np.mean(rng.choice(v1,len(v1),replace=True))
    p=float((1+np.sum(np.abs(perms)>=abs(observed)))/(1+repetitions));ci=np.percentile(boots,[2.5,97.5])
    result=dict(group_a=g1,group_b=g2,independent_units_a=len(v1),independent_units_b=len(v2),metric=metric,mean_a=float(v1.mean()),mean_b=float(v2.mean()),difference_b_minus_a=observed,bootstrap_ci95=[float(ci[0]),float(ci[1])],permutation_p_value=p,method='group mean / whole-recording bootstrap / permutation, exploratory',seed=seed,repetitions=repetitions)
    dest=_outfolder(out_dir);_json(dest/'statistica_gruppi.json',result)
    (dest/'rapporto_statistico.txt').write_text('CONFRONTO TRA GRUPPI DI REGISTRAZIONI\n'+json.dumps(result,indent=2,ensure_ascii=False)+'\nLe p-value non sono prova biologica; attenzione a confondenti e campionamento non indipendente.\n',encoding='utf-8')
    return result

def notebook(project_dir,action='show',text='',hypothesis='',event_ref='',software_version='4.0',source_file=None):
    root=_outfolder(project_dir);p=root/'quaderno_ricerca.json'
    entries=json.loads(p.read_text(encoding='utf-8')) if p.exists() else []
    if action=='add':
        if not text.strip():raise ValueError('Nota vuota')
        entries.append(dict(date_utc=datetime.now(timezone.utc).isoformat(),note=text,hypothesis=hypothesis,event_ref=event_ref,software_version=software_version,source_sha256=_digest(source_file) if source_file else None))
        _json(p,entries)
    elif action!='show':raise ValueError('Operazione non disponibile')
    lines=['QUADERNO DI RICERCA BIOACUSTICA','', 'Annotazioni umane, non verifiche automatiche.','']
    for i,row in enumerate(entries,1):
        lines += [f'{i}. {row["date_utc"]}',f'Ipotesi: {row.get("hypothesis","")}',f'Riferimento: {row.get("event_ref","")}',f'Nota: {row["note"]}','']
    report=root/'quaderno_ricerca_accessibile.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # DOCX opzionale: accessibile, senza introdurre una dipendenza obbligatoria.
    try:
        from docx import Document
        doc=Document();doc.add_heading('Quaderno di ricerca bioacustica',0)
        for i,row in enumerate(entries,1):
            doc.add_heading(f'Nota {i} — {row["date_utc"]}',level=1)
            for key in ('hypothesis','event_ref','note','software_version','source_sha256'):
                if row.get(key):doc.add_paragraph(f'{key}: {row[key]}')
        doc.save(root/'quaderno_ricerca.docx')
    except ImportError:pass
    return dict(entries=len(entries),report=str(report),docx_available=(root/'quaderno_ricerca.docx').is_file())

def stereo_ridge_sonification(points_csv,out_dir,output_fs=16000,speed=4.,min_pitch=250.,max_pitch=1400.,max_tracks=20):
    """Sonificazione stereo di traiettorie. Il pan stereo NON localizza la sorgente originale."""
    rows=_read(points_csv);groups={}
    for r in rows:
        tid=r.get('track') or r.get('traccia') or r.get('track_id');tm=r.get('time_s') or r.get('tempo_s') or r.get('time');freq=r.get('frequency_hz') or r.get('frequenza_hz')
        if tid in (None,'') or tm in (None,'') or freq in (None,''):continue
        groups.setdefault(tid,[]).append((_finite(tm),_finite(freq)))
    groups={k:sorted(v) for k,v in groups.items() if len(v)>=2}
    groups=dict(sorted(groups.items(),key=lambda kv:-len(kv[1]))[:max_tracks])
    if not groups:raise ValueError('Nessuna traccia temporale disponibile per la sonificazione')
    t0=min(v[0][0] for v in groups.values());t1=max(v[-1][0] for v in groups.values())
    if not 0<speed<=50:raise ValueError('Velocita di sonificazione non valida')
    length=int((t1-t0)*speed*output_fs)+output_fs//5
    if length>output_fs*600:raise ValueError('Sonificazione oltre 10 minuti: ridurre la durata')
    out=np.zeros((length,2),np.float64);legend=[]
    all_freq=np.array([f for points in groups.values() for _,f in points]);lo=max(1,float(all_freq.min()));hi=max(lo+1,float(all_freq.max()))
    for i,(tid,pts) in enumerate(groups.items()):
        src_t=np.array([p[0] for p in pts]);src_f=np.array([p[1] for p in pts]);panning=-.85+1.7*(i/max(1,len(groups)-1))
        output_t=(src_t-t0)*speed;first=max(0,int(output_t[0]*output_fs));last=min(length,int(output_t[-1]*output_fs))
        if last<=first:continue
        timevec=np.arange(first,last)/output_fs
        frequency=np.interp(timevec,output_t,src_f)
        pitch=min_pitch+(np.log(np.maximum(frequency,1)/lo)/np.log(hi/lo))*(max_pitch-min_pitch)
        phase=2*np.pi*np.cumsum(pitch)/output_fs
        envelope=np.ones(len(phase));ramp=min(len(phase)//2,int(.02*output_fs))
        if ramp>0:envelope[:ramp]=np.linspace(0,1,ramp);envelope[-ramp:]=np.linspace(1,0,ramp)
        tone=.12*np.sin(phase)*envelope
        out[first:last,0]+=tone*math.sqrt((1-panning)/2);out[first:last,1]+=tone*math.sqrt((1+panning)/2)
        legend.append(dict(track=tid,start_s=float(src_t[0]),end_s=float(src_t[-1]),pan=round(panning,2),median_original_hz=round(float(np.median(src_f)),2)))
    level=np.max(np.abs(out))
    if level>0:out*=.85/level
    dest=_outfolder(out_dir);sf.write(dest/'creste_stereo.wav',out,output_fs)
    _csv(dest/'legenda_creste.csv',['track','start_s','end_s','pan','median_original_hz'],legend)
    (dest/'rapporto_sonificazione.txt').write_text('Sonificazione stereo sintetica, velocita modificata, pitch rimappato; NON preserva frequenze assolute, distanze o posizioni fisiche. Legenda in CSV.\n',encoding='utf-8')
    return dict(tracks=len(legend),wav=str(dest/'creste_stereo.wav'))

def inspect_points(points_csv,at_s):
    rows=_read(points_csv);found=[]
    for r in rows:
        t=r.get('time_s') or r.get('tempo_s') or r.get('time')
        if t not in (None,'') and abs(float(t)-float(at_s))<=.02:found.append(r)
    return found

def self_test():
    with tempfile.TemporaryDirectory(prefix='bioacustica_research_tests_') as td:
        root=Path(td);fs=12000;t=np.arange(3*fs)/fs
        x=np.zeros(len(t));x[int(.5*fs):int(.7*fs)]=.4*np.sin(2*np.pi*500*t[int(.5*fs):int(.7*fs)])
        x[int(1.5*fs):int(1.7*fs)]=.4*np.sin(2*np.pi*700*t[int(1.5*fs):int(1.7*fs)])
        wav=root/'campione.wav';sf.write(wav,x,fs)
        ann=root/'annotazioni.csv';assert len(annotation_action(ann,'add',audio=wav,start=.5,end=.7,label='tono'))==1
        assert len(annotation_action(ann,'update',index=1,label='tono_500'))==1
        raven=annotation_action(ann,'export-raven');assert Path(raven).is_file()
        result=stream_detect(wav,root/'stream',block_s=.5,overlap_s=.08,max_blocks=2)
        assert not result['complete'];result=stream_detect(wav,root/'stream',block_s=.5,overlap_s=.08)
        assert result['complete'] and result['total_blocks']==6
        matched=template_search(wav,wav,root/'template',ref_start=.5,ref_end=.7,min_score=.35)
        assert len(matched)>=1,matched
        whistles=whistle_tracks(wav,root/'whistles',min_hz=200,max_hz=1000,min_frames=3)
        assert isinstance(whistles,list)
        clicks=click_trains(wav,root/'clicks',duration_s=3,min_clicks=2)
        assert isinstance(clicks,list)
        stat_rows=[];rng=np.random.default_rng(3)
        for grp,shift in [('A',0),('B',2)]:
            for j in range(5):
                for k in range(3):stat_rows.append(dict(condition=grp,recording=f'{grp}_{j}',spectral_centroid_hz=shift+rng.normal(scale=.2)))
        table=root/'stats.csv';_csv(table,list(stat_rows[0]),stat_rows);z=group_statistics(table,root/'stats');assert z['independent_units_a']==5
        nb=notebook(root/'notebook','add',text='Osservazione sperimentale',hypothesis='H0');assert nb['entries']==1
        points=root/'points.csv';_csv(points,['track','time_s','frequency_hz'],[dict(track=i,time_s=k*.02,frequency_hz=200+i*30+k*2) for i in (1,2) for k in range(20)])
        son=stereo_ridge_sonification(points,root/'son');assert sf.info(son['wav']).channels==2
    print('RICERCA 4.0: test di annotazione, import Raven, streaming+resume, template, click, fischi, statistica per registrazione, quaderno, stereo sonificazione superati. NON validazione biologica.')
    return True
