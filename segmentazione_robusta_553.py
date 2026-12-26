"""Controlli riproducibili di segmentazione; NON validazione della specie."""
from __future__ import annotations
import csv
import json
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


def robust_energy_events(x, fs, margin_db=6.0, min_duration_s=.025, merge_gap_s=.07):
    """Metodo ALTERNATIVO: RMS 10 ms, smoothing e isteresi; non tarato su specie."""
    x=np.asarray(x,dtype=float)
    if x.ndim != 1 or fs<=0 or not np.all(np.isfinite(x)):
        raise ValueError('Audio mono e frequenza di campionamento validi richiesti')
    if len(x)<max(64,int(fs*.05)):
        return []
    hop=max(1,int(round(fs*.01)))
    blocks=(len(x)+hop-1)//hop
    padded=np.pad(x,(0,blocks*hop-len(x)))
    rms=np.sqrt(np.mean(padded.reshape(blocks,hop)**2,axis=1))
    db=20*np.log10(np.maximum(rms,1e-10))
    smoothed=ndimage.uniform_filter1d(db,size=max(1,int(round(.035*fs/hop))),mode='nearest')
    baseline=float(np.percentile(smoothed,20))
    strong=smoothed>=baseline+margin_db
    weak=smoothed>=baseline+max(0.,margin_db-2.)
    runs=[];begin=None
    for i,active in enumerate(weak):
        if active and begin is None:begin=i
        if begin is not None and (not active or i==len(weak)-1):
            end=i if active else i-1
            if np.any(strong[begin:end+1]):runs.append([begin,end])
            begin=None
    merged=[]
    maxgap=int(round(merge_gap_s*fs/hop))
    for a,b in runs:
        if merged and a-merged[-1][1]-1<=maxgap:merged[-1][1]=b
        else:merged.append([a,b])
    return [(float(a*hop/fs),float(min(len(x),(b+1)*hop)/fs),
             float(np.max(smoothed[a:b+1])-baseline))
            for a,b in merged if (b-a+1)*hop/fs>=min_duration_s]


def matches(reference,candidates,minimum_iou=.25):
    """Associazione uno-a-uno; somiglianza di intervalli, NON accuratezza biologica."""
    a=list(reference);b=list(candidates)
    if not a or not b:return [],list(range(len(a))),list(range(len(b)))
    iou=np.zeros((len(a),len(b)))
    for i,(s,e,*_) in enumerate(a):
        for j,(u,v,*_) in enumerate(b):
            inter=max(0,min(e,v)-max(s,u))
            uni=max(e,v)-min(s,u)
            iou[i,j]=inter/uni if uni>0 else 0.
    # dummy cols allow unmatched reference events.
    benefit=np.where(iou>=minimum_iou,1+iou,0)
    row,col=linear_sum_assignment(-np.c_[benefit,np.zeros((len(a),len(a)))])
    paired=[(int(i),int(j),float(iou[i,j])) for i,j in zip(row,col)
            if j<len(b) and iou[i,j]>=minimum_iou]
    matched_a={i for i,_,_ in paired};matched_b={j for _,j,_ in paired}
    return paired,[i for i in range(len(a)) if i not in matched_a],[j for j in range(len(b)) if j not in matched_b]


def check_audio_segmentation(x,fs,baseline_events,threshold_db=6.,min_iou=.25,mode="classica"):
    """Prove senza riferimento biologico. Ripetibili e con seed dichiarato."""
    # Import locale per evitare dipendenza circolare.
    from laboratorio_bioacustica_pro import spectrogram,frame_features,detect_events
    x=np.asarray(x,dtype=float)
    base=[tuple(v) for v in baseline_events]
    def classical(samples):
        f,t,p=spectrogram(samples,fs,40,10)
        return detect_events(t,frame_features(f,t,p)['energy_db'],margin_db=threshold_db)
    if mode not in ('classica','robusta'):raise ValueError('Modalita segmentazione sconosciuta')
    primary=classical if mode=='classica' else lambda samples:robust_energy_events(samples,fs,threshold_db)
    alternative=(lambda samples:robust_energy_events(samples,fs,threshold_db)) if mode=='classica' else classical
    r=alternative(x)
    shift_samples=int(round(.25*fs));shift=shift_samples/fs
    padded=np.r_[np.zeros(shift_samples),x]
    shifted=[(max(0,a-shift),max(0,b-shift),c) for a,b,c in primary(padded) if b>shift]
    rng=np.random.default_rng(5532026)
    std=float(np.sqrt(np.mean(x*x)))
    noisy=primary(x+rng.normal(0,max(std*.0316228,1e-9),size=len(x)))
    lowered=primary(x*.5)
    variations={'rilevatore_alternativo':r,'volume_meno6db':lowered,
                'rumore_aggiunto_30db_sotto_rms':noisy,'ritardo_250ms':shifted}
    diag={};per_event={i:[] for i in range(len(base))}
    for name,candidate in variations.items():
        paired,missed,extra=matches(base,candidate,min_iou)
        for i,j,v in paired:per_event[i].append((name,v))
        diag[name]={'conteggio':len(candidate),'corrispondenze_uno_a_uno':len(paired),
                    'eventi_originali_senza_corrispondenza':len(missed),
                    'eventi_nuovi_non_abbinati':len(extra),
                    'iou_mediana_abbinati':(float(np.median([v for _,_,v in paired])) if paired else None)}
    rows=[]
    for i,(start,end,_) in enumerate(base):
        hits=per_event[i]
        rows.append({'evento':i+1,'inizio_s':round(start,6),'fine_s':round(end,6),
             'verifiche_con_corrispondenza':len(hits),'verifiche_totali':len(variations),
             'indice_concordanza_metodi_e_perturbazioni':round(len(hits)/len(variations),3),
             'iou_mediana_sulle_corrispondenze':(round(float(np.median([v for _,v in hits])),3) if hits else None),
             'avvertenza':('discordanza: verificare manualmente' if len(hits)<3 else 'concordanza descrittiva, non verita biologica')})
    return {'metodo_principale':mode, 'secondo_metodo':('RMS a 10 ms con isteresi' if mode=='classica' else 'STFT classica'),
            'test':diag,'per_evento':rows,'soglia_iou':min_iou,
            'seed_rumore':5532026, 'rumore_snr_rms_db':30,
            'nota':('La concordanza tra due algoritmi non e precision o recall e NON valida la specie. '
                    'L aggiunta di rumore cambia il segnale, non costituisce ripetizione indipendente. '
                    'Spostamenti e clipping possono modificare le stime; non selezionare la soglia su questi cinque file.')}


def write_assessment(out,result):
    out.mkdir(parents=True,exist_ok=True)
    (out/'stabilita_segmentazione.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=result['per_evento']
    with (out/'stabilita_eventi.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else ['evento'])
        writer.writeheader();writer.writerows(rows)
    lines=['STABILITÀ DELLA SEGMENTAZIONE (NON VALIDAZIONE BIOLOGICA)',
           'Confronti uno-a-uno e intersezione/unione di intervalli; 4 perturbazioni/metodi.']
    for k,v in result['test'].items():
        lines.append(f"{k}: {v['conteggio']} eventi, {v['corrispondenze_uno_a_uno']} corrispondenze, "
                     f"{v['eventi_originali_senza_corrispondenza']} mancanti, "
                     f"{v['eventi_nuovi_non_abbinati']} aggiuntivi.")
    lines.append(f"Eventi con meno di 3 corrispondenze su 4: {sum(r['verifiche_con_corrispondenza']<3 for r in rows)} su {len(rows)}.")
    lines.append(result['nota'])
    (out/'stabilita_segmentazione_accessibile.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return lines
