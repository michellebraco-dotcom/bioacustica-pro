#!/usr/bin/env python3
"""Test non distruttivi su cartelle temporanee della migrazione e della ricerca."""
import os
from pathlib import Path
import tempfile

with tempfile.TemporaryDirectory(prefix='bio556_') as td:
    base = Path(td)
    src = base / 'icloud' / 'bio acustica'
    dst = base / 'Documents' / 'Bioacustica'
    os.environ['BIOACUSTICA_HOME'] = str(dst)
    os.environ['BIOACUSTICA_CLOUD_ROOT'] = str(src)
    os.environ['BIOACUSTICA_CONFIG_DIR'] = str(base / 'settings')
    import migra_progetti_556 as migr
    import laboratorio_bioacustica_pro as lab
    (src / 'Progetti' / 'Esperimento 1').mkdir(parents=True)
    (src / 'Registrazioni').mkdir()
    original = src / 'Registrazioni' / 'balena.wav'
    original.write_bytes(b'RIFF0123456789')
    report = src / 'Progetti' / 'Esperimento 1' / 'rapporto_scientifico_unificato_accessibile.txt'
    report.write_text('Rapporto storico', encoding='utf-8')
    (src / 'Progetti' / 'Esperimento 1' / 'rapporto_completo_analisi_e_confronto_accessibile.txt').write_text('Confronto', encoding='utf-8')
    before = [ (p.relative_to(src), migr.sha256(p)) for p in src.rglob('*') if p.is_file() ]
    plan = migr.migrate(src, dst)
    assert plan['file_individuati'] == 3
    assert not dst.exists(), 'Preview should not create dirs'
    result = migr.migrate(src, dst, execute=True)
    assert result['completata'] and result['file_verificati'] == 3, result
    assert result['file_copiati'] == 3
    assert [(p.relative_to(src), migr.sha256(p)) for p in src.rglob('*') if p.is_file()] == before
    lab.configure_root(dst)
    found = lab.previous_analyses()
    assert any(x.name == report.name and 'Archivio_iCloud' in str(x) for x in found), found
    assert any(x.name == 'rapporto_completo_analisi_e_confronto_accessibile.txt' for x in found)
    again = migr.migrate(src, dst, execute=True)
    assert again['completata'] and again['file_copiati'] == 0 and again['file_gia_identici'] == 3
    copy = dst / 'Archivio_iCloud' / 'bio acustica' / 'Registrazioni' / 'balena.wav'
    copy.write_bytes(b'conflicting data')
    conflicts = migr.migrate(src, dst, execute=True)
    assert not conflicts['completata'] and 'Registrazioni/balena.wav' in conflicts['conflitti']
    assert copy.read_bytes() == b'conflicting data'
    assert original.read_bytes() == b'RIFF0123456789'
    copy.write_bytes(original.read_bytes())
    result = migr.migrate(src, dst, execute=True)
    assert result['completata']
    # A migration completed can now hide iCloud duplicate results from discovery.
    # Use a temporary monkey-patch for local_root, not the actual home folder.
    lab.local_root = lambda: dst
    lab.activate_local_migration(src, result)
    lab.register_folder(src)  # Anche vecchie preferenze non devono duplicare i report
    report_items = lab.previous_analyses()
    assert len([x for x in report_items if x.name == report.name]) == 1, report_items
    assert lab.ROOT == dst.resolve()
    try:
        migr.migrate(src, src / 'under_the_source', execute=False)
        raise AssertionError('Nested destination accepted')
    except ValueError:
        pass
    if hasattr(os, 'symlink'):
        (src / 'link_to_external').symlink_to(original)
        summary = migr.migrate(src, dst, execute=True)
        assert not summary['completata'] and summary['collegamenti_non_copiati']
print('TEST MIGRAZIONE 5.5.6: anteprima, copia SHA256, ripresa, conflitti, rilevamento e originali intatti OK')
