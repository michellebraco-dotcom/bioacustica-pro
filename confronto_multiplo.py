#!/usr/bin/env python3
"""Confronto esplorativo, tracciabile e prudente fra analisi; nessun riconoscimento di specie."""
from pathlib import Path
import csv, json, math, os, tempfile
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

FIELDS=('duration_s','centroid_hz','bandwidth_hz','peak_frequency_hz','median_flatness')
SCALE=np.array([.55,.65,.65,.65,.25], dtype=float)
MIN_EVENT_S=.08
MAX_CLIPPING_PERCENT=10.0
MAX_EVENT_CLIPPING_PERCENT=1.0
MAX_FLAT_TOP_PERCENT=1.0

def _float(value):
    try: x=float(value)
    except (TypeError,ValueError): return None
    return x if math.isfinite(x) else None

def _vector(event):
    values=[]
    for i,name in enumerate(FIELDS):
        x=_float(event.get(name))
        if x is None or x<0: return None
        values.append(math.log1p(x) if i<4 else x)
    return np.asarray(values,dtype=float)/SCALE

def _csv_out(target, rows, fields):
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                         dir=target.parent,prefix='.bioacustica_',suffix='.tmp',delete=False) as fh:
            temporary=Path(fh.name)
            writer=csv.DictWriter(fh,fieldnames=fields,extrasaction='ignore')
            writer.writeheader();writer.writerows(rows)
        os.replace(temporary,target)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)

def compare_many(folders,destination,top_n=5,min_event_s=MIN_EVENT_S):
    """Esclude dal ranking eventi brevi, fallback globale e file molto saturi.

    Le caratteristiche storiche restano descrittive e non normalizzate per banda comune.
    Una distanza minore NON prova alcuna somiglianza biologica.
    """
    paths=list(dict.fromkeys(str(Path(f).expanduser().resolve()) for f in folders))
    if len(paths)<2:raise ValueError('Seleziona almeno due cartelle diverse')
    if not 1<=top_n<=100:raise ValueError('top_n deve essere tra 1 e 100')
    if not 0<min_event_s<=10:raise ValueError('Durata minima non valida')
    metadata=[]; valid=[]; skipped=[]; all_n=0
    for path in paths:
        folder=Path(path); src=folder/'eventi_dettaglio.json'
        if not src.is_file():raise FileNotFoundError('Manca eventi_dettaglio.json: '+str(src))
        records=json.loads(src.read_text(encoding='utf-8'))
        if not isinstance(records,list):raise ValueError('Elenco eventi non valido: '+str(src))
        provenance={}
        try: provenance=json.loads((folder/'parametri_e_provenienza.json').read_text(encoding='utf-8'))
        except FileNotFoundError:pass  # Anche i vecchi risultati senza provenienza sono leggibili.
        if not isinstance(provenance,dict):raise ValueError('Provenienza non valida: '+path)
        clipping=_float(provenance.get('clipping_percent'))
        flat_top=_float(provenance.get('flat_top_percent'))
        fs=_float(provenance.get('sample_rate_hz'))
        fallback=('events_initial' in provenance and provenance.get('events_initial')==0)
        meta={'progetto':path,'eventi':len(records),'eventi_confrontabili':0,
              'campionamento_hz':fs,'clipping_percent':clipping,'flat_top_percent':flat_top,
              'fallback_globale':fallback,
              'eventi_rilevati':provenance.get('events_initial'),
              'limite_eventi':provenance.get('max_events_requested')}
        metadata.append(meta)
        all_n+=len(records)
        for k,e in enumerate(records,1):
            if not isinstance(e,dict):raise ValueError('Evento non valido: '+path)
            event_id=str(e.get('id',k)); reason=[]
            duration=_float(e.get('duration_s'))
            v=_vector(e)
            if duration is None or duration < min_event_s-1e-9:
                reason.append(f'durata inferiore a {min_event_s:.3f} secondi')
            if fallback:reason.append('intervallo globale: nessun evento isolato')
            # Le versioni precedenti non registravano il clipping per evento;
            # in quel caso non inventiamo la misura mancante.
            event_clipping=_float(e.get('clipped_percent'))
            if event_clipping is not None and event_clipping >= MAX_EVENT_CLIPPING_PERCENT:
                reason.append(f'evento con saturazione digitale {event_clipping:.2f}%')
            flat_top_event=_float(e.get('flat_top_percent'))
            if flat_top_event is not None and flat_top_event>=MAX_FLAT_TOP_PERCENT:
                reason.append(f'altopiani ripetuti nell evento {flat_top_event:.2f}%')
            if flat_top is not None and flat_top>=MAX_FLAT_TOP_PERCENT:
                reason.append(f'altopiani ripetuti nel file {flat_top:.2f}%')
            if clipping is not None and clipping>=MAX_CLIPPING_PERCENT:
                reason.append(f'saturazione digitale {clipping:.2f}%')
            if v is None:reason.append('caratteristiche mancanti o non finite')
            if reason:
                skipped.append({'progetto':path,'evento':event_id,'durata_s':duration,
                                'motivo':'; '.join(reason)})
                continue
            valid.append((path,event_id,v,fs))
            meta['eventi_confrontabili']+=1
    # Conserva tutte le distanze calcolabili per la tracciabilita, ma impedisce che
    # dati con frequenze di acquisizione diverse (o ignote) entrino nella classifica.
    # Anche il campionamento uguale NON garantisce la medesima risposta dell'idrofono.
    pairs=[];homogeneous=[];unverified=[]
    for i,(pa,ea,veca,fsa) in enumerate(valid):
        for pb,eb,vecb,fsb in valid[i+1:]:
            if pa==pb:continue
            same_fs=fsa is not None and fsb is not None and abs(fsa-fsb)<0.5
            result={'progetto_a':pa,'evento_a':ea,'progetto_b':pb,'evento_b':eb,
                    'distanza_standardizzata':round(float(np.linalg.norm(veca-vecb)),8),
                    'campionamento_compatibile':('si' if same_fs else 'non_verificato_o_diverso')}
            pairs.append(result)
            (homogeneous if same_fs else unverified).append(result)
    pairs.sort(key=lambda x:x['distanza_standardizzata'])
    homogeneous.sort(key=lambda x:x['distanza_standardizzata'])
    unverified.sort(key=lambda x:x['distanza_standardizzata'])
    # NON mescolare cluster tra frequenze di acquisizione diverse. Per ottenere
    # raggruppamenti fra registrazioni devono esistere almeno due registrazioni
    # nello stesso gruppo di campionamento. Le etichette sono LOCALI a quel gruppo.
    clusters=[]
    by_fs={}
    for pa,ea,v,fs in valid:
        if fs is not None:
            by_fs.setdefault(int(round(fs)),[]).append((pa,ea,v))
    for fs, members in sorted(by_fs.items()):
        if len(members)<2 or len({m[0] for m in members})<2:
            continue
        mat=np.asarray([m[2] for m in members],dtype=float)
        labels=fcluster(linkage(mat,method='average',metric='euclidean'),t=2.5,criterion='distance')
        clusters.extend({'progetto':pa,'evento':ea,'campionamento_hz':fs,
                         'cluster_esplorativo':f'{fs}Hz_gruppo_{int(labels[i])}'}
                        for i,(pa,ea,_) in enumerate(members))
    output=Path(destination).expanduser();output.mkdir(parents=True,exist_ok=True)
    columns=['progetto_a','evento_a','progetto_b','evento_b','distanza_standardizzata','campionamento_compatibile']
    _csv_out(output/'tutte_le_coppie_eventi.csv',pairs,columns)
    _csv_out(output/'coppie_campionamento_omogeneo.csv',homogeneous,columns)
    _csv_out(output/'coppie_campionamento_diverso_o_ignoto.csv',unverified,columns)
    _csv_out(output/'raggruppamenti_esplorativi.csv',clusters,['progetto','evento','campionamento_hz','cluster_esplorativo'])
    _csv_out(output/'eventi_esclusi_dal_confronto.csv',skipped,['progetto','evento','durata_s','motivo'])
    report=['CONFRONTO MULTIPLO ACCESSIBILE - BIOACUSTICA PRO 5.5.3',
            'RIGORE: distanze descrittive, NON probabilita di stessa specie o comunicazione.',
            f'Progetti selezionati: {len(paths)}; eventi descritti: {all_n}; eventi confrontabili: {len(valid)};',
            f'Esclusi dal confronto: {len(skipped)}; coppie calcolate: {len(pairs)}.',
            f'Coppie con campionamento uguale: {len(homogeneous)}; con campionamento diverso/ignoto: {len(unverified)} (FUORI DALLA CLASSIFICA).',
            f'Filtro minimo: {min_event_s:.3f} secondi. Saturazione >= {MAX_CLIPPING_PERCENT:.0f}%: esclusione precauzionale.',
            'Intervalli globali senza eventi isolati: esclusi dai confronti evento per evento.',
            'Eventi con saturazione digitale >= 1% esclusi dal ranking (se misura disponibile).',
            'File/eventi con >= 1% di appiattimenti consecutivi a grande ampiezza esclusi dal ranking; controllo prudenziale e NON prova storica di clipping.',
            'Cluster generati soltanto fra registrazioni con campionamento uguale; etichette locali a ciascuna frequenza.',
            'Le coppie con campionamento diverso/ignoto sono archiviate in CSV a parte ma escluse dalla classifica.',
            'Anche a frequenza di campionamento uguale il confronto rimane esplorativo senza calibrazione e banda comune.',
            'Caratteristiche (non armonizzate per banda): '+', '.join(FIELDS),'','PROGETTI:']
    for m in metadata:
        report.append(f"{m['progetto']}: {m['eventi_confrontabili']}/{m['eventi']} eventi confrontabili; "
                      f"frequenza campionamento {m['campionamento_hz']} Hz; "
                      f"clipping {m['clipping_percent']}%; altopiani {m['flat_top_percent']}%; eventi rilevati {m['eventi_rilevati']}; "
                      f"limite esplicito {m['limite_eventi']}.")
    report+=['','ESCLUSIONI (integrali):']
    report.extend(f"{e['progetto']}, evento {e['evento']}, durata {e['durata_s']}: {e['motivo']}" for e in skipped)
    report+=['','COPPIE CON DISTANZA NUMERICA MINORE (non prova somiglianza biologica):']
    if homogeneous:
        report.extend(f"{x['progetto_a']} evento {x['evento_a']} / {x['progetto_b']} evento {x['evento_b']}: "
                      f"{x['distanza_standardizzata']:.3f}, campionamento {x['campionamento_compatibile']}" for x in homogeneous[:top_n])
    else:report.append('Nessuna coppia con campionamento omogeneo: nessuna classifica prodotta.')
    report+=['','LIMITI ESSENZIALI:',
             'Una distanza euclidea tra cinque numeri NON riconosce specie o individui.',
             'Per confronti scientifici servono bande e strumenti omogenei, campioni annotati e validazione indipendente.',
             'Sorgenti sovrapposte, rumore navale, saturazione e segmentazione automatica alterano le misure.',
             'Le creste e la F0 non sono inclusi in questa distanza; i cluster sono solo esplorativi.',
             'Le frequenze di campionamento uguali non dimostrano banda comune, microfoni equivalenti o comparabilita biologica.']
    (output/'confronto_multiplo_accessibile.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (output/'confronto_multiplo.json').write_text(json.dumps({
        'progetti':metadata,'features':FIELDS,'soglia_durata_min_s':min_event_s,
        'soglia_esclusione_clipping_percent':MAX_CLIPPING_PERCENT,
        'esclusioni':skipped,'coppie':pairs,'coppie_campionamento_omogeneo':homogeneous,
        'coppie_campionamento_diverso_o_ignoto':unverified,'cluster':clusters,'criterio_cluster':'solo stessa frequenza campionamento e almeno due registrazioni; esplorativo'
    },ensure_ascii=False,indent=2),encoding='utf-8')
    # Un solo documento completo: riporta confronto e rapporti scientifici individuali (quando presenti).
    full=report+['','=====================','RAPPORTI COMPLETI PER REGISTRAZIONE',
                 'Le sezioni seguenti sono trascritte senza ricalcolare i risultati.']
    for meta in metadata:
        folder=Path(meta['progetto']);source=folder/'rapporto_scientifico_unificato_accessibile.txt'
        full+=['','---------------------','ANALISI: '+str(folder)]
        try:full.append(source.read_text(encoding='utf-8'))
        except FileNotFoundError:full.append('Rapporto individuale non disponibile in questa cartella.')
    (output/'rapporto_completo_analisi_e_confronto_accessibile.txt').write_text('\n'.join(full)+'\n',encoding='utf-8')
    return {'progetti':len(paths),'eventi':all_n,'eventi_confrontabili':len(valid),
            'eventi_esclusi':len(skipped),'coppie':len(pairs),
            'coppie_nel_ranking':len(homogeneous),'coppie_fuori_ranking':len(unverified),
            'gruppi_cluster':len(set(c['campionamento_hz'] for c in clusters)),
            'output':str(output)}
