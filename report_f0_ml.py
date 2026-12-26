"""Esporta nella cartella analisi risultati F0 e creste gia' calcolati.
Nessuna stima duplicata e nessun addestramento automatico senza etichette.
"""
import csv
from pathlib import Path
from collections import Counter


def _rows(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def export(analysis_folder, destination):
    source = Path(analysis_folder)
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    estimates = _rows(source / 'stime_fondamentale.csv')
    ridges = _rows(source / 'creste_spettrali.csv')
    rows = []
    accepted = 0
    for r in estimates:
        candidate = (r.get('consenso_candidato_hz') or '').strip()
        try:
            value = float(candidate)
            if not (0 < value < float('inf')):
                candidate = ''
        except ValueError:
            candidate = ''
        if candidate:
            accepted += 1
        rows.append({'evento': r.get('evento', ''), 'tempo_s': r.get('tempo_s', ''),
                     'f0_candidata_hz': candidate,
                     'metodi_concordi': r.get('metodi_concordi', ''),
                     'stato': 'candidata_da_verificare' if candidate else 'non_determinabile'})
    with (target / 'f0_stime_esistenti.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['evento', 'tempo_s', 'f0_candidata_hz', 'metodi_concordi', 'stato'])
        w.writeheader()
        w.writerows(rows)
    from descrizione_creste_accessibile import describe
    ridge_description = describe(source)
    (target / 'descrizione_creste_accessibile.txt').write_text(ridge_description + '\n', encoding='utf-8')
    counts = Counter(r.get('evento', '') for r in rows)
    report = [
        'ANALISI ACUSTICA — F0 E CRESTE GIA CALCOLATE',
        f'Finestre di stima F0: {len(rows)}; con candidata numerica: {accepted}; senza candidata: {len(rows)-accepted}.',
        f'Eventi con almeno una finestra F0: {len(counts)}; creste spettrali per evento: {len(ridges)}.',
        'Le stime sono copiate dai risultati del motore acustico: nessuna nuova analisi o duplicazione.',
        'Una candidata F0 non equivale a una frequenza biologicamente validata.',
        'Il clustering ML esistente non addestra un modello per la F0; servirebbero dati annotati indipendenti.',
        'Il numero di creste non indica il numero di vocalizzazioni e non prova relazioni armoniche.',
        'Dettagli: f0_stime_esistenti.csv e descrizione_creste_accessibile.txt.',
    ]
    (target / 'rapporto_f0_e_creste.txt').write_text('\n'.join(report)+'\n', encoding='utf-8')
    return target / 'rapporto_f0_e_creste.txt'
