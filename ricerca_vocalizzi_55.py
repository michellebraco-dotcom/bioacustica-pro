"""Ricerca vocalizzi 5.5: strumenti esplorativi; non identificano specie.
Riutilizza l'estrattore 5.4 e gli strumenti 5.3 senza duplicarli.
"""
from pathlib import Path
import csv, json, math, statistics
from collections import Counter
import numpy as np
from scipy.cluster.vq import kmeans2
from riconoscimento_vocalizzi_54 import extract, save_report

COLUMNS=('inizio_s','fine_s','etichetta','specie_annotata','note')
FEATURES=('durata_s','centroide_hz','picco_hz','larghezza_hz','modulazione','energia_rms')

def annotations_template(events, destination):
    """CSV con eventi candidati: l'utente assegna manualmente etichette."""
    path=Path(destination).expanduser()
    if path.exists(): raise FileExistsError(str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    import tempfile,os
    with tempfile.NamedTemporaryFile('w',encoding='utf-8-sig',newline='',dir=path.parent,delete=False) as tmp:
        writer=csv.DictWriter(tmp,fieldnames=COLUMNS);writer.writeheader()
        for event in events:
            writer.writerow({'inizio_s':event['inizio_s'],'fine_s':event['fine_s'],'etichetta':'da_verificare','specie_annotata':'','note':''})
        temp=tmp.name
    os.replace(temp,path)
    return str(path)

def read_annotations(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'inizio_s','fine_s'}.issubset(reader.fieldnames or []):raise ValueError('Colonne richieste: inizio_s, fine_s')
        rows=[]
        for row in reader:
            start,end=float(row['inizio_s']),float(row['fine_s'])
            if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end):raise ValueError('Intervallo non valido')
            rows.append({'inizio_s':start,'fine_s':end,'etichetta':row.get('etichetta',''),'specie_annotata':row.get('specie_annotata',''),'note':row.get('note','')})
    return rows

def group_events(events,k=3):
    """Clustering esplorativo su caratteristiche log-trasformate e standardizzate."""
    if not events:return {'gruppi':[],'nota':'Nessun evento'}
    if not 1<=k<=len(events):raise ValueError('Numero gruppi fuori intervallo')
    x=np.array([[math.log1p(max(0,float(e[key]))) for key in FEATURES] for e in events])
    if not np.isfinite(x).all():raise ValueError('Caratteristiche non finite')
    scale=x.std(axis=0);scale[scale<1e-10]=1
    z=(x-x.mean(axis=0))/scale
    if k==1: labels=np.zeros(len(events),dtype=int)
    else:
        _,labels=kmeans2(z,k,minit='points',iter=40,seed=42)
    return {'gruppi':[{'evento':i+1,'gruppo':int(label)+1} for i,label in enumerate(labels)],'numero_gruppi':k,'nota':'Gruppi acustici esplorativi, non specie; verificare stabilita e annotazioni.'}

def sequences(events,max_gap_s=2.0):
    if max_gap_s<0:raise ValueError('Intervallo negativo')
    ordered=sorted(enumerate(events,1),key=lambda p:float(p[1]['inizio_s']))
    groups=[];current=[];last=None
    for idx,e in ordered:
        start,end=float(e['inizio_s']),float(e['fine_s'])
        if last is not None and start-last>max_gap_s:
            groups.append(current);current=[]
        current.append((idx,e));last=max(last or end,end)
    if current:groups.append(current)
    return [{'sequenza':i+1,'eventi':[idx for idx,_ in group],
             'inizio_s':group[0][1]['inizio_s'],'fine_s':max(e['fine_s'] for _,e in group),
             'intervalli_inizio_s':[round(float(group[j][1]['inizio_s'])-float(group[j-1][1]['inizio_s']),4) for j in range(1,len(group))]}
            for i,group in enumerate(groups)]

def temporal_trends(events):
    if not events:return {'eventi':0,'nota':'Nessun evento'}
    out={'eventi':len(events)}
    for key in ('picco_hz','durata_s','centroide_hz'):
        values=[float(e[key]) for e in events]
        out[key]={'media':statistics.mean(values),'mediana':statistics.median(values),'minimo':min(values),'massimo':max(values)}
        if len(values)>1:
            t=np.array([float(e['inizio_s']) for e in events]);y=np.array(values)
            out[key]['pendenza_per_secondo']=float(np.dot(t-t.mean(),y-y.mean())/np.dot(t-t.mean(),t-t.mean())) if np.dot(t-t.mean(),t-t.mean())>0 else None
    return out

def compare_periods(results):
    """Confronta risultati di registrazioni: NON corregge per diversa durata o sforzo di campionamento."""
    rows=[]
    for result in results:
        duration=float(result.get('durata_analizzata_s',0));events=result['eventi']
        rows.append({'file':result.get('file',''),'durata_s':duration,'eventi':len(events),
                     'eventi_per_minuto':round(60*len(events)/duration,4) if duration>0 else None,
                     'picco_mediano_hz':statistics.median(float(e['picco_hz']) for e in events) if events else None})
    return {'registrazioni':rows,'avvertenza':'Confronti descrittivi: condizioni, sensori e rilevabilita possono differire.'}

def report_text(data):
    lines=['BIOACUSTICA PRO 5.5 - RAPPORTO ESPLORATIVO','',
           'Non identifica specie e non dimostra comunicazione animale. Verificare manualmente eventi e dati.','']
    for key,value in data.items():
        lines.extend([str(key).replace('_',' ').upper(),json.dumps(value,ensure_ascii=False,indent=2,default=str),''])
    return '\n'.join(lines)

def save_accessible_report(data,path):
    """Rapporto .txt o .docx, mai sovrascrive; docx richiede python-docx."""
    path=Path(path).expanduser();path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(str(path))
    if path.suffix.lower()=='.txt':
        from tempfile import NamedTemporaryFile
        import os
        with NamedTemporaryFile('w',encoding='utf-8',dir=path.parent,delete=False) as tmp:
            tmp.write(report_text(data));name=tmp.name
        os.replace(name,path)
    elif path.suffix.lower()=='.docx':
        from docx import Document
        doc=Document();doc.add_heading('Bioacustica Pro 5.5 - Rapporto esplorativo',0)
        doc.add_paragraph('Risultati esplorativi: non identificano specie. Verificare le annotazioni.')
        for key,value in data.items():
            doc.add_heading(str(key).replace('_',' '),level=1)
            doc.add_paragraph(json.dumps(value,ensure_ascii=False,indent=2,default=str))
        doc.save(path)
    else:raise ValueError('Usare estensione .txt o .docx')
    return str(path)

def interactive():
    print('RICERCA VOCALIZZI 5.5 - ANALISI ESPLORATIVA')
    while True:
        print('1. Analizza eventi, gruppi, sequenze e variazioni')
        print('2. Prepara CSV per annotazione umana')
        print('3. Leggi e verifica CSV annotato')
        print('4. Confronta periodi o registrazioni')
        print('5. Controlla qualita audio WAV')
        print('6. Confronto statistico esplorativo di due gruppi')
        print('7. Guida scientifica e limiti')
        print('0. Indietro')
        choice=input('Scelta: ').strip()
        if choice=='0':return
        if choice not in ('1','2','3','4','5','6','7'):print('Scelta non valida');continue
        try:
            if choice in ('5','6','7'):
                from controlli_scientifici_55 import quality_report, compare_groups, scientific_guidance
                if choice=='7': print(scientific_guidance());continue
                if choice=='5':
                    data={'qualita_audio':quality_report(input('Percorso WAV: ').strip().strip('\"'))}
                else:
                    print('Inserisci misure di sessioni o individui indipendenti, separate da punto e virgola.')
                    a=[float(v.strip()) for v in input('Gruppo A: ').split(';') if v.strip()]
                    b=[float(v.strip()) for v in input('Gruppo B: ').split(';') if v.strip()]
                    data={'statistica':compare_groups(a,b)}
                print(report_text(data))
                destination=input('Salva rapporto .txt o .docx (Invio per saltare): ').strip().strip('\"')
                if destination:print('Creato:',save_accessible_report(data,destination))
                continue
            if choice=='3':
                path=input('Percorso CSV: ').strip().strip('"')
                rows=read_annotations(path)
                print('Annotazioni valide:',len(rows),'Etichette:',dict(Counter(r['etichetta'] for r in rows)))
                continue
            if choice=='4':
                paths=[p.strip().strip('"') for p in input('File audio separati da punto e virgola: ').split(';') if p.strip()]
                if not paths:raise ValueError('Nessun file')
                data={'confronto_periodi':compare_periods([extract(p) for p in paths])}
            else:
                result=extract(input('Percorso audio: ').strip().strip('"'))
                events=result['eventi'];print('Eventi candidati:',len(events))
                if choice=='2':
                    destination=input('Percorso nuovo CSV: ').strip().strip('"')
                    print('Creato:',annotations_template(events,destination));continue
                k=min(3,len(events))
                data={'sorgente':result['file'],'numero_eventi':len(events),
                      'raggruppamento':group_events(events,k) if k else {'gruppi':[]},
                      'sequenze':sequences(events),'variazioni':temporal_trends(events)}
            print(report_text(data))
            destination=input('Salva rapporto .txt o .docx (Invio per saltare): ').strip().strip('"')
            if destination:print('Creato:',save_accessible_report(data,destination))
        except (ValueError,OSError,ImportError,RuntimeError) as e:print('Operazione non completata:',e)
