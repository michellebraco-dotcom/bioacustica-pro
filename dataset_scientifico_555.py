#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bioacustica 5.5.5 - raccolta scalabile e riprendibile di clip Watkins.

Mantiene gli WAV originali. Nessun download durante installazione o import.
Le etichette sono archivistiche, non identificazioni biologiche indipendenti.
Il raggruppamento per sessione e' prudente, ma non garantisce individui distinti.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
import hashlib
import io
import json
import os
import re
import tempfile
import csv
import shutil

import soundfile as sf

from dataset_scientifico_554 import (WHOI_REPO, WHOI_URL, WHOI_CREDIT, WHOI_TERMS,
    COLUMNS, atomic_csv, sha256, build_index, train, package_audio)

FIELDS = COLUMNS + ['note', 'group_basis', 'format', 'duration_s', 'samplerate_hz']
STORAGE_NOTICE = ('Lo streaming Hugging Face puo scaricare blocchi Parquet molto piu grandi '
                  'dei WAV selezionati. E richiesta una connessione stabile; controlla spazio e traffico.')


def storage_root():
    """Radice DATI locale e stabile, indipendente dalla cartella del Terminale.

    Impostare BIOACUSTICA_DATASET_ROOT per scegliere esplicitamente altra posizione.
    Nessun download viene spostato silenziosamente su iCloud o nella cartella programma.
    """
    chosen = os.environ.get('BIOACUSTICA_DATASET_ROOT', '').strip()
    if chosen:
        return Path(chosen).expanduser().resolve()
    return (Path.home() / 'Documents' / 'Bioacustica' / 'Dataset_Scientifici').resolve()


def storage_path(value, kind='dataset'):
    """Percorsi assoluti invariati; relativi sotto una radice sempre esplicita.

    I nomi relativi dei dataset, indici e modelli vengono collocati in aree
    separate, anche quando il programma e avviato da una directory casuale.
    """
    if not str(value or '').strip():
        raise ValueError('Percorso vuoto: indica una cartella valida')
    path = Path(value).expanduser()
    if not path.is_absolute() and ('..' in path.parts or str(path) in ('.','')):
        raise ValueError('Percorso relativo non sicuro: usa un nome senza .. oppure un percorso assoluto')
    if not path.is_absolute():
        folder = {'dataset': '', 'index': 'Indici', 'model': 'Modelli'}[kind]
        path = storage_root() / folder / path
    return path.resolve()


def check_existing_entries(dest, entries):
    """Validazione del catalogo prima di riprendere: niente percorsi esterni o dati corrotti."""
    checked = set()
    keys = set()
    for item in entries:
        rel = Path(item['path'])
        if rel.is_absolute() or '..' in rel.parts or rel.suffix.lower() != '.wav':
            raise ValueError('Percorso non sicuro nel catalogo: '+str(rel))
        path = (dest / rel).resolve()
        if dest not in path.parents or not path.is_file() or path in checked:
            raise ValueError('File mancante, duplicato o fuori dataset: '+str(rel))
        if sha256(path) != item.get('sha256'):
            raise ValueError('SHA-256 non corrisponde: '+str(rel))
        key = (item.get('label'),item.get('record_id'))
        if key in keys or not all(key) or not item.get('group'):
            raise ValueError('Catalogo incompleto o ID duplicato: '+str(rel))
        keys.add(key)
        checked.add(path)



def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix='.temp_', delete=False) as fh:
        tmp = Path(fh.name)
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write('\n')
    os.replace(tmp, path)


def parse_group(row):
    """Gruppo prudente: stesso giorno+luogo insieme, altrimenti prefisso nastro presunto.

    ATTENZIONE: il prefisso del numero e' una convenzione esplorativa, non una
    garanzia che il nastro sia lo stesso: questo viene riportato esplicitamente.
    """
    date = str(row.get('observation_date') or '').strip()[:10]
    loc = row.get('location') or {}
    names = loc.get('name') if isinstance(loc, dict) else None
    place = (str(names[0]).strip() if isinstance(names, list) and names else '')
    if date and place:
        return 'day_location:'+hashlib.sha256((date+'|'+place.casefold()).encode()).hexdigest()[:20], 'date_location'
    rec = str(row.get('record_number') or '').strip()
    if len(rec) >= 6 and re.fullmatch(r'[A-Za-z0-9_-]+', rec):
        return 'record_prefix:'+rec[:5].casefold(), 'record_prefix_inferred_unverified'
    return None, 'unverified'


def _read_csv(path):
    if not Path(path).exists(): return []
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def _audio_meta(raw):
    if not isinstance(raw, bytes) or len(raw) < 44:
        raise ValueError('Audio mancante o troppo breve')
    if raw[:4] not in (b'RIFF', b'RF64') or raw[8:12] != b'WAVE':
        raise ValueError('Formato non-WAV: evito ricodifiche con perdita di qualita')
    with sf.SoundFile(io.BytesIO(raw)) as audio:
        if audio.samplerate < 250 or audio.frames < int(audio.samplerate * .20):
            raise ValueError('Campionamento/durata insufficiente')
        return round(audio.frames / audio.samplerate, 5), int(audio.samplerate)


def _pin_revision():
    try:
        from huggingface_hub import HfApi
        sha = HfApi().dataset_info(WHOI_REPO).sha
    except Exception as exc:
        raise RuntimeError('Non riesco a ottenere la revisione immutabile del dataset. '
                           'Controlla connessione e libreria huggingface_hub.') from exc
    if not sha or not re.fullmatch(r'[a-f0-9]{40}', sha):
        raise RuntimeError('Impronta revisione Hugging Face non valida')
    return sha


def _rows_remote(revision, skip):
    try:
        from datasets import load_dataset, Audio
    except ImportError as exc:
        raise RuntimeError('Manca datasets: python3 -m pip install datasets soundfile huggingface_hub') from exc
    ds = load_dataset(WHOI_REPO, split='train', streaming=True, revision=revision)
    # Compatibile con versioni recenti e precedenti di datasets.
    if hasattr(ds, 'decode'):
        ds = ds.decode(False)
    else:
        ds = ds.cast_column('audio', Audio(decode=False))
    if skip:
        ds = ds.skip(skip)
    return iter(ds)


def collect(destination, *, species=None, per_species=150, max_total=3000,
            batch=100, max_mb=2048, max_scanned=15248, max_per_group=10,
            rows_provider=None, pinned_revision=None):
    """Scarica UN LOTTO, interrompibile/riprendibile, senza sovrascrivere WAV.

    rows_provider e pinned_revision servono ai test offline; normalmente si usa
    la revisione verificata e lo streaming dell'archivio WHOI.
    """
    for name, v in {'per_species':per_species,'max_total':max_total,'batch':batch,
                    'max_mb':max_mb,'max_scanned':max_scanned,'max_per_group':max_per_group}.items():
        if not isinstance(v, int) or v < 1:
            raise ValueError(f'{name} deve essere un intero positivo')
    wanted = set(species) if species else None
    if wanted is not None and (not wanted or any(not x.strip() for x in wanted)):
        raise ValueError('Specie richieste vuote')
    dest = storage_path(destination, "dataset")
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint = dest / 'stato_dataset.json'
    catalog = dest / 'catalogo_provenienza.csv'
    revision = (pinned_revision or
                (json.loads(checkpoint.read_text(encoding='utf-8')).get('config',{}).get('revision') if checkpoint.exists() else None)
                or _pin_revision())
    cfg = dict(source=WHOI_REPO, revision=revision, species=sorted(wanted) if wanted else 'TUTTE',
               per_species=per_species, max_total=max_total, max_per_group=max_per_group)
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding='utf-8'))
        if state.get('config') != cfg:
            raise ValueError('Parametri o revisione differenti: usa la stessa configurazione per riprendere; '
                             'per un nuovo esperimento scegli una cartella diversa')
    else:
        if catalog.exists() or any(dest.iterdir()):
            raise ValueError('La cartella contiene file senza checkpoint: non li sovrascrivo')
        state = dict(config=cfg, scanned=0, files=0, total_wav_bytes=0,
                     source_url=WHOI_URL, credit=WHOI_CREDIT, terms=WHOI_TERMS,
                     warning='Etichette archivistiche, possibili suoni misti e gruppi inferiti. '
                             'CV di gruppo NON costituisce convalida indipendente di specie.',
                     completed=False)
        atomic_json(checkpoint, state)
        atomic_csv(catalog, FIELDS, [])
    entries = _read_csv(catalog)
    check_existing_entries(dest, entries)
    counts = Counter(e['label'] for e in entries)
    groups = defaultdict(Counter)
    seen = set()
    for e in entries:
        seen.add((e['label'], e['record_id']))
        groups[e['label']][e['group']] += 1
    bytes_saved = sum((dest/e['path']).stat().st_size for e in entries)
    if len(entries) >= max_total or state['scanned'] >= max_scanned or state['completed']:
        return summarize(dest, state, entries, in_batch=0)
    rows = (iter(islice(rows_provider, int(state['scanned']), None)) if rows_provider is not None
            else _rows_remote(revision, int(state['scanned'])))
    downloaded = 0
    new_skipped = Counter()
    try:
        while state['scanned'] < max_scanned and len(entries) < max_total and downloaded < batch:
            try: row = next(rows)
            except StopIteration:
                state['completed'] = True
                break
            state['scanned'] += 1
            species_name = str(row.get('scientific_name') or '').strip()
            if not species_name or (wanted is not None and species_name not in wanted):
                continue
            if counts[species_name] >= per_species:
                continue
            record_id = str(row.get('record_number') or '').strip()
            if not record_id or (species_name, record_id) in seen:
                new_skipped['duplicati_o_id_mancante'] += 1
                continue
            group, basis = parse_group(row)
            if not group or groups[species_name][group] >= max_per_group:
                new_skipped['gruppo_non_verificabile_o_sovraccarico'] += 1
                continue
            obj = row.get('audio')
            raw = obj.get('bytes') if isinstance(obj, dict) else None
            try:
                duration, rate = _audio_meta(raw)
            except (ValueError, OSError, RuntimeError):
                new_skipped['audio_non_valido_o_non_wav'] += 1
                continue
            if bytes_saved + len(raw) > max_mb * 1024 * 1024:
                new_skipped['quota_spazio'] += 1
                break
            # La quota WAV non controlla la cache Parquet di Hugging Face.
            # Questa verifica controlla solo lo spazio del volume di destinazione.
            if shutil.disk_usage(dest).free < len(raw) + 64 * 1024 * 1024:
                raise OSError('Spazio insufficiente sul disco di destinazione; libera almeno 64 MiB oltre il prossimo audio')
            # Il percorso deriva da digest/ID interno, mai dai nomi immessi dal server.
            name_hash = hashlib.sha256((species_name+'|'+record_id).encode()).hexdigest()[:20]
            target_rel = Path('audio') / (name_hash + '.wav')
            target = dest / target_rel
            if target.exists():
                # Un WAV rimasto dopo una interruzione non viene sovrascritto.
                # Solo bytes identici sono recuperabili nel nuovo catalogo.
                if sha256(target) != hashlib.sha256(raw).hexdigest():
                    raise ValueError('File preesistente con contenuto diverso: '+str(target))
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile('wb', prefix='.scaricamento_',
                        suffix='.wav', delete=False, dir=target.parent) as fh:
                    temp = Path(fh.name)
                    fh.write(raw)
                    fh.flush(); os.fsync(fh.fileno())
                try:
                    if sha256(temp) != hashlib.sha256(raw).hexdigest():
                        raise ValueError('Verifica SHA-256 fallita')
                    os.replace(temp, target)
                finally:
                    temp.unlink(missing_ok=True)
            # Non conserviamo dati di localizzazione precisa superflui.
            location = row.get('location') or {}
            names = location.get('name') if isinstance(location, dict) else None
            site = str(names[0]) if isinstance(names, list) and names else ''
            entry = dict(path=target_rel.as_posix(), label=species_name, group=group,
                         start_s='', end_s='', source=WHOI_URL, record_id=record_id,
                         date=str(row.get('observation_date') or ''), site=site,
                         license='WHOI: personal/academic, noncommercial; attribution required',
                         sha256=sha256(target), note=str(row.get('note') or '')[:400],
                         group_basis=basis, format='original WAV; no resampling',
                         duration_s=duration, samplerate_hz=rate)
            entries.append(entry)
            seen.add((species_name, record_id))
            counts[species_name] += 1
            groups[species_name][group] += 1
            bytes_saved += len(raw)
            downloaded += 1
            if downloaded % 10 == 0:
                print(f'Progresso: {len(entries)} WAV nel dataset; {state["scanned"]} righe remote esaminate.',flush=True)
            # Un checkpoint per WAV evita perdite di progresso anche con interruzioni.
            atomic_csv(catalog, FIELDS, entries)
            state.update(files=len(entries), total_wav_bytes=bytes_saved)
            atomic_json(checkpoint, state)
        state['completed'] = state.get('completed', False) or state['scanned'] >= max_scanned
    finally:
        state.update(files=len(entries), total_wav_bytes=bytes_saved)
        atomic_json(checkpoint, state)
    result = summarize(dest, state, entries, in_batch=downloaded)
    result['scarti_nel_lotto'] = dict(new_skipped)
    return result


def summarize(dest, state=None, rows=None, in_batch=0):
    dest = storage_path(dest, "dataset")
    if state is None: state=json.loads((dest/'stato_dataset.json').read_text(encoding='utf-8'))
    if rows is None: rows = _read_csv(dest/'catalogo_provenienza.csv')
    counts = Counter(r['label'] for r in rows)
    g = defaultdict(set)
    for r in rows: g[r['label']].add(r['group'])
    return dict(cartella_dataset=str(dest), cartella_audio=str(dest/"audio"),
                catalogo=str(dest/"catalogo_provenienza.csv"),
                stato=str(dest/"stato_dataset.json"),
                files=len(rows), acquisiti_questo_lotto=in_batch,
                posizioni_archivio_esaminate=state['scanned'],
                quota_max_totale=state['config']['max_total'],
                gruppi_per_specie={k:len(v) for k,v in sorted(g.items())},
                registrazioni_per_specie=dict(sorted(counts.items())),
                gruppi_inferiti=sum(r.get('group_basis')=='record_prefix_inferred_unverified' for r in rows),
                wav_bytes=sum((dest/r['path']).stat().st_size for r in rows if (dest/r['path']).exists()),
                archivio_esaurito=bool(state.get('completed')),
                nota='Queste NON sono identificazioni confermate né un test esterno indipendente. '
                     'Un lotto non e una sola connessione: i blocchi remoti possono essere grandi.')


def verify(destination):
    dest = storage_path(destination,"dataset").resolve(strict=True)
    rows = _read_csv(dest/'catalogo_provenienza.csv')
    if not rows: raise ValueError('Nessuna registrazione da verificare')
    seen_paths = set(); hashes = {}
    for row in rows:
        rel = Path(row['path'])
        path = (dest/rel).resolve(strict=True)
        if dest not in path.parents or path.suffix.lower() != '.wav':
            raise ValueError('Percorso non sicuro nel catalogo')
        if path in seen_paths: raise ValueError('Path duplicato nel catalogo')
        seen_paths.add(path)
        digest = sha256(path)
        if digest != row['sha256']:
            raise ValueError('SHA-256 non corrisponde: '+str(rel))
        key = (row['label'], row['record_id'])
        if key in hashes: raise ValueError('ID remoto duplicato')
        hashes[key] = digest
        if not row.get('group') or not row.get('label'):
            raise ValueError('Etichetta/gruppo non documentati')
    return dict(cartella_dataset=str(dest), verificati=len(rows),specie=dict(Counter(r['label'] for r in rows)),
                gruppi_inferiti=sum(r.get('group_basis')=='record_prefix_inferred_unverified' for r in rows),
                integrita_sha256='OK',
                avvertenza='Integrita informatica, NON validita biologica delle etichette')


def main():
    p = argparse.ArgumentParser(description='Bioacustica Pro 5.5.5 - dataset grandi e ripresa sicura')
    s = p.add_subparsers(dest='cmd', required=True)
    d = s.add_parser('scarica', help='Scarica un lotto; riesegui identico comando per riprendere')
    d.add_argument('--dest', default='Dataset_Watkins_555', help='Percorso assoluto oppure nome sotto ~/Documents/Bioacustica/Dataset_Scientifici')
    d.add_argument('--per-specie', type=int, default=150)
    d.add_argument('--max-totale', type=int, default=3000)
    d.add_argument('--lotto', type=int, default=100)
    d.add_argument('--max-mb', type=int, default=2048)
    d.add_argument('--max-per-gruppo', type=int, default=10)
    d.add_argument('--max-esaminate', type=int, default=15248)
    d.add_argument('--specie', nargs='+', default=None,
                   help='Nomi scientifici esatti; senza opzione tutte le specie')
    q = s.add_parser('verifica');q.add_argument('dataset')
    q = s.add_parser('stato');q.add_argument('dataset')
    q = s.add_parser('indicizza');q.add_argument('dataset');q.add_argument('--out',default='Indice_Watkins_555')
    q = s.add_parser('addestra');q.add_argument('indice');q.add_argument('--out',default='Modello_Watkins_555')
    q.add_argument('--gruppi-minimi',type=int,default=3)
    args = p.parse_args()
    if args.cmd=='scarica':
        result=collect(args.dest,species=args.specie,per_species=args.per_specie,
            max_total=args.max_totale,batch=args.lotto,max_mb=args.max_mb,
            max_per_group=args.max_per_gruppo,max_scanned=args.max_esaminate)
    elif args.cmd=='verifica': result=verify(args.dataset)
    elif args.cmd=='stato': result=summarize(args.dataset)
    elif args.cmd=='indicizza':
        check=verify(args.dataset)
        path_out=storage_path(args.out,'index')
        if path_out == storage_path(args.dataset,'dataset') or path_out.is_relative_to(storage_path(args.dataset,'dataset')):
            raise ValueError('Indice e dataset devono essere in cartelle separate')
        result=build_index(storage_path(args.dataset,'dataset'),path_out)
        result['integrita']=check['integrita_sha256']
        result['cartella_indice']=str(path_out)
    else:
        path_out=storage_path(args.out,'model')
        result=train(storage_path(args.indice,'index'),path_out,args.gruppi_minimi)
        result['cartella_modello']=str(path_out)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def interactive(input_fn=input, output=print):
    output('DATASET E MACHINE LEARNING 5.5.5 - PER USO SCIENTIFICO ESPLORATIVO')
    output('Archivio Watkins: uso personale e accademico non commerciale, attribuzione obbligatoria.')
    output(STORAGE_NOTICE)
    output('CARTELLA DATI PREDEFINITA (locale): '+str(storage_root()))
    output('Per cambiare posizione: imposta BIOACUSTICA_DATASET_ROOT o indica un percorso assoluto.')
    while True:
        output('1. Scarica un lotto di 100 registrazioni / riprendi il download nella stessa cartella')
        output('2. Conta le registrazioni gia scaricate')
        output('3. Verifica integrita SHA-256 e duplicati')
        output('4. Indicizza per ML, conservando i gruppi')
        output('5. Addestra il modello ESPLORATIVO, senza abilitarlo al riconoscimento specie')
        output('0. Torna al programma')
        action=input_fn('Scelta: ').strip()
        if action=='0': return 0
        try:
            if action=='1':
                if input_fn('Confermi download online, possibili GB trasferiti? Scrivi SI: ').strip()!='SI':continue
                dest=input_fn('Cartella dataset [Dataset_Watkins_555]: ').strip() or 'Dataset_Watkins_555'
                result=collect(dest)
            elif action=='2':result=summarize(input_fn('Cartella dataset: ').strip())
            elif action=='3':result=verify(input_fn('Cartella dataset: ').strip())
            elif action=='4':
                ds=input_fn('Cartella dataset: ').strip()
                out=input_fn('Indice [Indice_Watkins_555]: ').strip() or 'Indice_Watkins_555'
                verify(ds)
                path_out=storage_path(out,'index')
                if path_out == storage_path(ds,'dataset') or path_out.is_relative_to(storage_path(ds,'dataset')):
                    raise ValueError('Indice e dataset devono essere in cartelle separate')
                result=build_index(storage_path(ds,'dataset'),path_out)
                result['cartella_indice']=str(path_out)
            elif action=='5':
                ds=input_fn('Cartella indice: ').strip()
                out=input_fn('Modello [Modello_Watkins_555]: ').strip() or 'Modello_Watkins_555'
                path_out=storage_path(out,'model')
                result=train(storage_path(ds,'index'),path_out)
                result['cartella_modello']=str(path_out)
            else:output('Scelta non valida');continue
            output(json.dumps(result,ensure_ascii=False,indent=2))
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            output('Operazione non completata: '+str(exc))

if __name__=='__main__':main()
