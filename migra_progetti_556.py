#!/usr/bin/env python3
"""Migrazione verificata (solo copia) da iCloud Drive a Documenti/Bioacustica.

Non elimina, non modifica i sorgenti, non segue collegamenti simbolici e non
sovrascrive file differenti. I progetti storici mantengono la loro struttura in
Archivio_iCloud/<nome_copia_origine> per preservare riferimenti relativi.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def default_destination():
    return Path.home() / 'Documents' / 'Bioacustica'


def default_sources():
    base = Path.home() / 'Library' / 'Mobile Documents' / 'com~apple~CloudDocs'
    custom = os.environ.get('BIOACUSTICA_CLOUD_ROOT')
    paths = ([Path(custom).expanduser()] if custom else []) + [
        base / 'bio acustica', base / 'Bioacustica', base / 'Bio Acustica',
    ]
    visited = set()
    for p in paths:
        try:
            r = p.resolve()
            if r.is_dir():
                st = r.stat()
                identity = (st.st_dev, st.st_ino)
                if identity not in visited:
                    visited.add(identity)
                    yield r
        except (OSError, RuntimeError):
            continue


def choose_source(specified=None):
    if specified is not None:
        source = Path(specified).expanduser().resolve()
        if not source.is_dir():
            raise ValueError('Cartella di origine inesistente: ' + str(source))
        return source
    found = list(default_sources())
    if not found:
        raise ValueError('Nessuna cartella iCloud bio acustica trovata; indica --origine con il percorso esatto.')
    if len(found) > 1:
        raise ValueError('Trovate piu cartelle possibili: ' + '; '.join(map(str, found)) + '. Scegli --origine.')
    return found[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _within(path, ancestor):
    return path == ancestor or ancestor in path.parents


def validate_locations(source, root):
    source = Path(source).expanduser().resolve(strict=True)
    root = Path(root).expanduser().resolve()
    archive = root / 'Archivio_iCloud' / source.name
    if _within(root, source) or _within(source, root):
        raise ValueError('Origine e destinazione si sovrappongono: migrazione annullata')
    if source.is_symlink():
        raise ValueError('Origine tramite collegamento simbolico non supportata')
    if archive.exists() and archive.is_symlink():
        raise ValueError('Archivio di destinazione e un collegamento simbolico')
    return source, root, archive


def inventory(source):
    files = []
    unsafe = []
    total = 0
    for directory, names, filenames in os.walk(source, followlinks=False):
        parent = Path(directory)
        for name in names[:]:
            path = parent / name
            if path.is_symlink():
                unsafe.append(str(path.relative_to(source)))
                names.remove(name)
        for name in filenames:
            item = parent / name
            relative = item.relative_to(source)
            if item.is_symlink() or not item.is_file():
                unsafe.append(str(relative))
                continue
            try:
                size = item.stat().st_size
            except OSError as exc:
                raise OSError('Impossibile leggere: ' + str(item)) from exc
            files.append((relative, size))
            total += size
    return sorted(files), total, sorted(unsafe)


def migrate(source, dest=None, execute=False):
    root = Path(dest).expanduser() if dest else default_destination()
    source, root, archive = validate_locations(source, root)
    files, bytes_total, skipped_links = inventory(source)
    info = {
        'origine': str(source), 'destinazione': str(archive),
        'root_progetti': str(root), 'file_individuati': len(files),
        'dimensione_byte': bytes_total, 'collegamenti_non_copiati': skipped_links,
        'copia_eseguita': bool(execute), 'file_copiati': 0, 'file_gia_identici': 0,
        'file_verificati': 0, 'conflitti': [], 'errori': [],
        'sorgenti_originali_conservati': True,
        'completata': False, 'attiva_nuova_cartella': False,
    }
    if not execute:
        return info
    if skipped_links:
        info['errori'].append('Presenti collegamenti simbolici non copiati: migrazione non completa.')
    # La copia è riprendibile: un secondo avvio salta le copie già identiche.
    for relative, size in files:
        src = source / relative
        dst = archive / relative
        temp_path = None
        try:
            if src.is_symlink() or not src.is_file():
                raise ValueError('Origine cambiata: ' + str(src))
            if any(x.is_symlink() for x in (dst, *dst.parents) if _within(x, root)):
                raise ValueError('Destinazione contiene collegamenti simbolici: ' + str(dst))
            if dst.exists():
                if not dst.is_file():
                    raise FileExistsError('Conflitto con cartella: ' + str(dst))
                if dst.stat().st_size == size and sha256(src) == sha256(dst):
                    info['file_gia_identici'] += 1
                    info['file_verificati'] += 1
                    continue
                info['conflitti'].append(str(relative))
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Il file temporaneo viene scritto sullo stesso volume del risultato.
            with tempfile.NamedTemporaryFile(dir=dst.parent, prefix='.bio_migrazione_', delete=False) as tmp:
                temp_path = Path(tmp.name)
                with src.open('rb') as inp:
                    shutil.copyfileobj(inp, tmp, length=1024 * 1024)
            if sha256(src) != sha256(temp_path):
                raise OSError('SHA-256 differente dopo la copia: ' + str(relative))
            if dst.exists():
                raise FileExistsError('Un altro processo ha creato: ' + str(dst))
            os.replace(temp_path, dst)
            temp_path = None
            info['file_copiati'] += 1
            info['file_verificati'] += 1
        except (OSError, ValueError) as exc:
            info['errori'].append(str(relative) + ': ' + str(exc))
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    info['completata'] = not info['errori'] and not info['conflitti'] and info['file_verificati'] == len(files)
    # Rapporto fuori da Archivio_iCloud, per non interferire con il rilevamento.
    report_dir = root / 'Migrazione'
    report_dir.mkdir(parents=True, exist_ok=True)
    report_name = 'rapporto_migrazione_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    report_path = report_dir / (report_name + '.json')
    report_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    summary = [
        'BIOACUSTICA - MIGRAZIONE ICLOUD VERIFICATA',
        'Origine: ' + str(source), 'Destinazione: ' + str(archive),
        'File individuati: ' + str(len(files)),
        'File copiati: ' + str(info['file_copiati']),
        'File identici gia presenti: ' + str(info['file_gia_identici']),
        'File verificati: ' + str(info['file_verificati']),
        'Conflitti: ' + str(len(info['conflitti'])),
        'Errori: ' + str(len(info['errori'])),
        'Migrazione completa: ' + ('SI' if info['completata'] else 'NO'),
        'ATTENZIONE: iCloud originale non e stato modificato o eliminato.',
        'Report tecnico: ' + str(report_path)
    ]
    (report_dir / (report_name + '.txt')).write_text('\n'.join(summary) + '\n', encoding='utf-8')
    info['rapporto'] = str(report_path)
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description='Copia verificata da iCloud Drive a Documenti/Bioacustica (originali intatti)')
    p.add_argument('--origine', type=Path, help='Cartella iCloud originale (autodetect per bio acustica)')
    p.add_argument('--dest', type=Path, default=default_destination(), help='Radice locale Documenti/Bioacustica')
    p.add_argument('--copia', action='store_true', help='Esegue una copia SHA-256, senza cancellare originali')
    args = p.parse_args(argv)
    try:
        source = choose_source(args.origine)
        result = migrate(source, args.dest, args.copia)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if not args.copia or result['completata'] else 2
    except (OSError, ValueError) as exc:
        print('MIGRAZIONE NON COMPLETATA:', exc)
        return 1


if __name__ == '__main__':
    sys.exit(main())
