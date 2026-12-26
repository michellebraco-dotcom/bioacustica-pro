"""Rapporto testuale unificato, senza inferenze biologiche non supportate."""
from pathlib import Path
import csv, json

def _read(path):
    try: return path.read_text(encoding='utf-8').strip()
    except (OSError,UnicodeError): return 'Non disponibile.'

def _rows(path):
    try:
        with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    except (OSError,UnicodeError,csv.Error):return []



def _full_data_appendix(root):
    """Trascrive i risultati testuali e strutturati esistenti, senza ricalcolare misure.

    Il rapporto resta leggibile da screen reader, con intestazioni e righe numerate.
    """
    sections = ["", "9. ALLEGATO INTEGRALE DEI RISULTATI DISPONIBILI",
                "Le tabelle seguenti sono dati prodotti dai moduli originali; non costituiscono validazione biologica."]
    # Include risultati annidati (ML, analisi avanzate, clustering, sequenze, F0, creste).
    # Non incorpora WAV, grafici, codice, registrazioni o il rapporto stesso.
    allowed = {'.csv', '.json', '.txt'}
    skip = {'rapporto_scientifico_unificato_accessibile.txt', 'rapporto_accessibile.txt',
            'rapporto_avanzato_accessibile.txt', 'rapporto_automatico_ml.txt',
            'rapporto_sequenze.txt'}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in allowed or path.name in skip:
            continue
        rel = path.relative_to(root)
        # Non includere materiale estraneo in sottocartelle temporanee.
        if any(part.startswith('.') or part == '__pycache__' for part in rel.parts):
            continue
        sections += ['', 'FILE: ' + str(rel)]
        try:
            if path.suffix.lower() == '.csv':
                rows = _rows(path)
                if not rows:
                    sections.append('Nessuna riga di dati disponibile.')
                else:
                    sections.append(f'Righe dati: {len(rows)}.')
                    for i, row in enumerate(rows, 1):
                        sections.append(f'Riga {i}: ' + '; '.join(f'{key}: {value}' for key, value in row.items()))
            elif path.suffix.lower() == '.json':
                obj = json.loads(path.read_text(encoding='utf-8-sig'))
                sections.append(json.dumps(obj, ensure_ascii=False, indent=2))
            else:
                sections.append(path.read_text(encoding='utf-8-sig').strip())
        except (OSError, UnicodeError, ValueError, csv.Error) as exc:
            sections.append(f'File non leggibile: {type(exc).__name__}: {exc}')
    return sections

def create(analysis_dir):
    root=Path(analysis_dir)
    if not root.is_dir():raise FileNotFoundError(root)
    ml=root/'Intelligenza_acustica_3_0'
    acoustic=_read(root/'rapporto_accessibile.txt')
    advanced=_read(root/'Analisi_avanzate_2_0'/'rapporto_avanzato_accessibile.txt')
    ml_report=_read(ml/'rapporto_automatico_ml.txt')
    events=_rows(ml/'eventi_da_analizzare.csv')
    features=_rows(ml/'caratteristiche_eventi.csv')
    problems=_read(ml/'caratteristiche_eventi.problemi.txt')
    exclusions=_rows(ml/'caratteristiche_eventi.esclusioni.csv')
    lines=['BIOACUSTICA PRO - RAPPORTO SCIENTIFICO UNIFICATO ACCESSIBILE',
           'Documento descrittivo: non identifica automaticamente specie o comportamenti.',
           '', '1. RIEPILOGO E TRACCIABILITA',
           f'Eventi inviati al modulo ML: {len(events)}.',
           f'Righe di caratteristiche ML prodotte: {len(features)}.',
           'Attenzione: una riga di caratteristiche non dimostra che un evento sia biologico.',
           '', '2. ANALISI ACUSTICA',acoustic,'',
           '3. QUALITA DEL SEGNALE E ANALISI AVANZATE',advanced,'',
           '4. MACHINE LEARNING',ml_report,'',
           '5. ESCLUSIONI E PROBLEMI',problems,
           f'Esclusioni tracciate individualmente: {len(exclusions)}.',
           *[f"Evento di ingresso {e.get('input_row','?')}: {e.get('reason','motivo non disponibile')}" for e in exclusions[:100]],
           'Elenco integrale: Intelligenza_acustica_3_0/caratteristiche_eventi.esclusioni.csv',
           'Sequenza di tutti gli eventi, inclusi quelli non analizzabili dal ML: Intelligenza_acustica_3_0/sequenza_tutti_eventi.csv']
    if events and len(events)!=len(features):
        lines += [f'Differenza numerica: {len(events)-len(features)} righe in meno nel risultato ML.',
                  'Verificare le motivazioni individuali nel CSV delle esclusioni; non interpretare eventi esclusi come assenza di suono.']
    elif events:
        lines.append('Numero di righe in ingresso e in uscita uguale; non prova la corrispondenza evento per evento.')
    else:
        lines.append('Manifest degli eventi ML non disponibile: impossibile verificare le esclusioni.')
    from descrizione_creste_accessibile import describe
    try:
        provenance=json.loads(_read(root/'parametri_e_provenienza.json'))
        if float(provenance.get('clipping_percent',0))>=1:
            lines += [f"AVVISO QUALITA: {provenance['clipping_percent']:.2f}% di campioni vicini alla saturazione; le misure spettrali possono essere alterate."]
        if int(provenance.get('events_initial',0))==0 and len(events)>0:
            lines += ['ATTENZIONE: nessun evento isolato automaticamente; gli intervalli inviati al ML possono essere finestre esplorative globali, non vocalizzazioni isolate.']
        if provenance.get('events_initial',0)>provenance.get('events_exported',0):
            lines += [f"Eventi rilevati {provenance['events_initial']}, esportati {provenance['events_exported']}: selezione precedente al ML."]
    except (OSError,ValueError,TypeError,KeyError): pass
    if len(events) and len(features)+len(exclusions)!=len(events):
        lines += [f'AVVISO TRACCIABILITA: {len(events)} eventi in ingresso, {len(features)} righe ML e {len(exclusions)} esclusioni: i conteggi non si riconciliano; verificare manifest e log.']
    lines += ['', '6. CRESTE SPETTRALI - DESCRIZIONE ACCESSIBILE',describe(root)]
    lines += ['', '6A. FREQUENZA FONDAMENTALE E CRESTE: RISULTATI ESISTENTI',_read(root/'rapporto_f0_e_creste.txt'),'','7. SEQUENZE',_read(ml/'rapporto_sequenze.txt'),'',
              '8. LIMITI E VALIDAZIONE',
              'Nessuna precision, recall, F1 o accuratezza biologica senza annotazioni indipendenti.',
              'I livelli dBFS non equivalgono a dB re 1 microPa senza calibrazione documentata.',
              'La sonificazione e sintetica e non sostituisce la registrazione originale.',
              'Eventi e creste possono includere rumore e artefatti.',
              'Il confronto fra registrazioni richiede protocolli e campioni indipendenti.','']
    reconciliation=root/'Analisi_avanzate_2_0'/'dettagli_avanzati_eventi.json'
    try:
        detail=json.loads(reconciliation.read_text(encoding='utf-8'))
        rec=detail.get('riconciliazione_click')
        if rec:
            lines += ['', '8A. RICONCILIAZIONE IMPULSI GLOBALI E PER EVENTO',
                      f"Impulsi globali: {rec['globali']}; associati agli eventi esportati: {rec['associati_a_eventi_esportati']}; fuori dagli eventi: {rec['fuori_eventi_esportati']}.",
                      f"Somma conteggi per evento: {rec['somma_conteggi_per_evento']}.",rec['nota']]
    except (OSError,ValueError,KeyError,TypeError):
        pass
    try:
        provenance=json.loads((root/'parametri_e_provenienza.json').read_text(encoding='utf-8'))
        if float(provenance.get('clipping_percent') or 0)>=10:
            lines += ['AVVISO CRITICO: saturazione superiore al 10%; confronti di caratteristiche e clustering non affidabili senza verifica del segnale originale.']
        if int(provenance.get('events_initial') or 0)==0:
            lines += ['AVVISO: nessun evento isolato; eventuale intervallo completo e esplorativo e non dimostra vocalizzazione.']
    except (OSError,ValueError,TypeError):pass
    lines += _full_data_appendix(root)
    target=root/'rapporto_scientifico_unificato_accessibile.txt'
    import os,tempfile
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=root,prefix='.rapporto_',suffix='.tmp',delete=False) as f:
        temp=Path(f.name);f.write('\n'.join(lines))
    try:os.replace(temp,target)
    finally:temp.unlink(missing_ok=True)
    return target
