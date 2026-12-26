"""Bioacustica 5.4: rilevamento, confronto e valutazione di eventi acustici.
Non attribuisce specie: la somiglianza non e' una probabilita' biologica.
"""
from pathlib import Path
import csv
import json
import math
import numpy as np
from scipy.signal import stft
from laboratorio_bioacustica_pro import load_audio, detect_events, match_annotated_events

FEATURES = ('durata_s', 'centroide_hz', 'picco_hz', 'larghezza_hz', 'modulazione', 'energia_rms')

def extract(path, max_duration=180.0, margin_db=6.0):
    audio = load_audio(Path(path), max_duration_s=max_duration)
    x, fs = audio.samples, audio.fs
    nperseg = min(len(x), max(128, int(fs * .04)))
    hop = max(1, nperseg // 4)
    f, t, z = stft(x, fs, nperseg=nperseg, noverlap=nperseg-hop, boundary=None)
    p = np.abs(z)**2
    power = np.sum(p, axis=0)
    db = 10*np.log10(np.maximum(power, 1e-20))
    found = detect_events(t, db, margin_db=margin_db, min_duration_s=.03)
    events=[]
    for start, end, strength in found:
        segment = x[max(0,int(start*fs)):min(len(x),int(end*fs))]
        if len(segment)<32:continue
        ff, tt, zz = stft(segment, fs, nperseg=min(len(segment),nperseg), boundary=None)
        spectrum=np.mean(np.abs(zz)**2,axis=1)
        total=float(spectrum.sum())
        if total<=1e-20:continue
        centroid=float(np.dot(ff,spectrum)/total)
        bandwidth=float(np.sqrt(np.dot((ff-centroid)**2,spectrum)/total))
        peak=float(ff[int(np.argmax(spectrum))])
        peak_track=ff[np.argmax(np.abs(zz)**2,axis=0)]
        modulation=float(np.std(peak_track)) if len(peak_track)>1 else 0.
        row={'inizio_s':round(float(start),4),'fine_s':round(float(end),4),
             'forza_db':round(float(strength),3),'durata_s':round(float(end-start),4),
             'centroide_hz':round(centroid,3),'picco_hz':round(peak,3),
             'larghezza_hz':round(bandwidth,3),'modulazione':round(modulation,3),
             'energia_rms':round(float(np.sqrt(np.mean(segment**2))),7)}
        events.append(row)
    return {'file':str(Path(path).resolve()),'frequenza_campionamento':fs,
            'durata_analizzata_s':round(audio.duration,3),'eventi':events,
            'avvertenza':'Eventi acustici candidati: non necessariamente vocalizzi o specie identificabili.'}

def similarity(a,b):
    # Relative log ratios avoid raw units dominating; heuristic, NOT calibrated probability.
    keys=('durata_s','centroide_hz','picco_hz','larghezza_hz','modulazione','energia_rms')
    distances=[]
    for key in keys:
        x,y=max(float(a[key]),1e-7),max(float(b[key]),1e-7)
        distances.append(abs(math.log(x/y)))
    return round(float(math.exp(-np.mean(distances))),5)

def compare(query, references, top=5):
    matches=[]
    for i,event in enumerate(query['eventi'],1):
        candidates=[]
        for ref in references:
            for j,other in enumerate(ref['eventi'],1):
                candidates.append({'riferimento':ref['file'],'evento_riferimento':j,
                                   'somiglianza_descrittiva':similarity(event,other)})
        candidates.sort(key=lambda r:r['somiglianza_descrittiva'],reverse=True)
        matches.append({'evento':i,'inizio_s':event['inizio_s'],'fine_s':event['fine_s'],
                        'corrispondenze':candidates[:top]})
    return {'confronti':matches,'nota':'Indice euristico di somiglianza da 0 a 1; NON e una probabilita di specie.'}

def evaluate(predicted, annotation_csv, iou_threshold=.3):
    actual=[]
    with open(annotation_csv,encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            start=float(row.get('inizio_s',row.get('start_s','nan')))
            end=float(row.get('fine_s',row.get('end_s','nan')))
            if not 0<=start<end:raise ValueError('Annotazione temporale non valida')
            actual.append((start,end))
    preds=[(e['inizio_s'],e['fine_s']) for e in predicted['eventi']]
    # Riutilizza il motore di matching della 5.3.3: niente secondo algoritmo IoU.
    matches = match_annotated_events(actual, preds, iou_threshold=iou_threshold)
    tp, fp, fn = matches['tp'], matches['fp'], matches['fn']
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall
          else (0.0 if precision is not None and recall is not None else None))
    return {'veri_positivi':tp,'falsi_positivi':fp,'falsi_negativi':fn,
            'precisione':precision,'richiamo':recall,'f1':f1,'iou_minimo':iou_threshold,
            'nota':'Valutazione del rilevamento temporale, non della identificazione della specie.'}

def save_report(data, output):
    output=Path(output).expanduser()
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError('File gia presente, non sovrascritto: '+str(output))
    import os,tempfile
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=output.parent,delete=False,suffix='.tmp') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.flush();os.fsync(stream.fileno());tmp=stream.name
    os.replace(tmp,output)
    return output

def interactive():
    print('RICONOSCIMENTO VOCALIZZI 5.4 - sperimentale, accessibile')
    while True:
        print('1. Rileva eventi in una registrazione')
        print('2. Confronta una registrazione con riferimenti')
        print('3. Valida il rilevamento con annotazioni CSV')
        print('0. Torna al menu principale')
        choice=input('Scelta: ').strip()
        if choice=='0':return
        if choice not in ('1','2','3'):print('Scelta non valida');continue
        try:
            source=input('Percorso registrazione WAV, FLAC o AIFF: ').strip().strip('"')
            result=extract(source)
            print('Eventi candidati rilevati:',len(result['eventi']))
            for i,e in enumerate(result['eventi'],1):
                print(f"Evento {i}: da {e['inizio_s']} a {e['fine_s']} secondi, picco {e['picco_hz']} Hz, centroide {e['centroide_hz']} Hz")
            if choice=='2':
                paths=input('Percorsi dei riferimenti separati da punto e virgola: ').split(';')
                refs=[extract(p.strip().strip('"')) for p in paths if p.strip()]
                result['confronto']=compare(result,refs)
                for m in result['confronto']['confronti']:
                    for match in m['corrispondenze']:
                        print('Evento',m['evento'],'simile a',match['riferimento'],
                              'evento',match['evento_riferimento'],'indice',match['somiglianza_descrittiva'])
            if choice=='3':
                annotation=input('Percorso CSV con colonne inizio_s e fine_s: ').strip().strip('"')
                result['valutazione']=evaluate(result,annotation)
                print('Metriche:',result['valutazione'])
            print(result['avvertenza'])
            destination=input('Percorso JSON del rapporto (Invio per non salvare): ').strip().strip('"')
            if destination:print('Salvato:',save_report(result,destination))
        except (OSError,ValueError,RuntimeError,ImportError) as exc:
            print('Operazione non completata:',exc)
            print('Nessun file precedente e stato modificato.')
