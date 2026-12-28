"""Test mirati, solo audio sintetico: guasti nella pubblicazione CSV.

Coprono le fasi pronto -> os.link -> verifica -> stato completo ->
rimozione parziale, e la riconciliazione in ripresa senza sovrascritture.
"""
import json, os, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
import scientifico_564 as s

PASS = []

def check(name, cond):
    assert cond, name
    PASS.append(name)
    print('PASS', name)

def make_wav(p, name='silenzio.wav', seconds=2):
    wav = p / name
    sf.write(wav, np.zeros(8000 * seconds, dtype='float64'), 8000)
    return wav

def paths(csv_path):
    return (csv_path.with_name(csv_path.name + '.parziale'),
            csv_path.with_name(csv_path.name + '.stato.json'))

def state_of(csv_path):
    return json.loads(paths(csv_path)[1].read_text(encoding='utf-8'))

def fail_state_once(*statuses):
    orig = s._state_update
    remaining = list(statuses)
    def faulty(path, data):
        if remaining and data.get('stato') == remaining[0]:
            remaining.pop(0)
            raise OSError('guasto simulato stato ' + data.get('stato', '?'))
        return orig(path, data)
    return patch.object(s, '_state_update', faulty)

with tempfile.TemporaryDirectory() as d:
    p = Path(d); wav = make_wav(p)

    # 1. Percorso normale + ripresa idempotente a lavoro completo.
    csv1 = p / 'ok.csv'
    r = s.finestre_audio(wav, eventi_csv=csv1)
    partial, state = paths(csv1)
    check('normale completo senza parziale', r['stato'] == 'completo' and csv1.exists() and not partial.exists())
    check('stato completo con hash', state_of(csv1)['stato'] == 'completo' and state_of(csv1)['csv_sha256'] == r['csv_sha256'])
    r2 = s.finestre_audio(wav, eventi_csv=csv1, riprendi=True)
    check('ripresa idempotente completo', r2['stato'] == 'completo' and r2['riconciliato'] is True and r2['finestre'] == 2)
    try:
        s.finestre_audio(wav, eventi_csv=csv1); raise AssertionError('sovrascrittura accettata')
    except FileExistsError:
        check('senza ripresa nessuna sovrascrittura', True)

    # 2. Guasto principale: stato completo fallisce dopo os.link.
    csv2 = p / 'guasto-completo.csv'
    with fail_state_once('completo'):
        try:
            s.finestre_audio(wav, eventi_csv=csv2); raise AssertionError('guasto non propagato')
        except OSError:
            pass
    partial, state = paths(csv2)
    check('guasto completo: finale e parziale presenti', csv2.exists() and partial.exists())
    check('guasto completo: stato interrotto', state_of(csv2)['stato'] == 'interrotto')
    before = csv2.read_bytes()
    r = s.finestre_audio(wav, eventi_csv=csv2, riprendi=True)
    check('riconciliazione dopo guasto completo', r['stato'] == 'completo' and r['riconciliato'] is True)
    check('riconciliazione: parziale rimosso, finale intatto', not partial.exists() and csv2.read_bytes() == before)
    check('riconciliazione: stato completo', state_of(csv2)['stato'] == 'completo')

    # 3. Guasto doppio: completo e interrotto falliscono, resta pronto.
    csv3 = p / 'guasto-doppio.csv'
    with fail_state_once('completo', 'interrotto'):
        try:
            s.finestre_audio(wav, eventi_csv=csv3); raise AssertionError('guasto non propagato')
        except OSError:
            pass
    partial, state = paths(csv3)
    check('guasto doppio: stato pronto, entrambi presenti', state_of(csv3)['stato'] == 'pronto' and csv3.exists() and partial.exists())
    r = s.finestre_audio(wav, eventi_csv=csv3, riprendi=True)
    check('riconciliazione da pronto', r['stato'] == 'completo' and not partial.exists())

    # 4. Stato vecchio senza csv_sha256: riconciliazione da contenuto/conteggi.
    csv4 = p / 'vecchio-stato.csv'
    with fail_state_once('completo'):
        try: s.finestre_audio(wav, eventi_csv=csv4)
        except OSError: pass
    partial, state = paths(csv4)
    data = state_of(csv4); data.pop('csv_sha256', None)
    state.write_text(json.dumps(data), encoding='utf-8')
    r = s.finestre_audio(wav, eventi_csv=csv4, riprendi=True)
    check('riconciliazione stato senza hash', r['stato'] == 'completo' and state_of(csv4)['csv_sha256'] == r['csv_sha256'])

    # 5. Guasto in fase pronto, prima di os.link: ripresa normale.
    csv5 = p / 'guasto-pronto.csv'
    with fail_state_once('pronto'):
        try:
            s.finestre_audio(wav, eventi_csv=csv5); raise AssertionError('guasto non propagato')
        except OSError:
            pass
    partial, state = paths(csv5)
    check('guasto pronto: nessun finale, parziale presente', not csv5.exists() and partial.exists())
    r = s.finestre_audio(wav, eventi_csv=csv5, riprendi=True)
    check('ripresa dopo guasto pronto', r['stato'] == 'completo' and csv5.exists() and not partial.exists())

    # 6. os.link fallisce: nessun finale, ripresa normale.
    csv6 = p / 'guasto-link.csv'
    with patch.object(os, 'link', side_effect=OSError('guasto simulato link')):
        try:
            s.finestre_audio(wav, eventi_csv=csv6); raise AssertionError('guasto non propagato')
        except OSError:
            pass
    partial, state = paths(csv6)
    check('guasto link: nessun finale, parziale presente', not csv6.exists() and partial.exists())
    r = s.finestre_audio(wav, eventi_csv=csv6, riprendi=True)
    check('ripresa dopo guasto link', r['stato'] == 'completo' and csv6.exists())

    # 7. Rimozione parziale fallisce dopo stato completo.
    csv7 = p / 'guasto-unlink.csv'
    orig_unlink = Path.unlink
    def faulty_unlink(self, missing_ok=False):
        if self.name.endswith('.parziale'):
            raise OSError('guasto simulato unlink parziale')
        return orig_unlink(self, missing_ok=missing_ok)
    with patch.object(Path, 'unlink', faulty_unlink):
        try:
            s.finestre_audio(wav, eventi_csv=csv7); raise AssertionError('guasto non propagato')
        except OSError:
            pass
    partial, state = paths(csv7)
    check('guasto unlink: stato completo, parziale presente', state_of(csv7)['stato'] == 'completo' and partial.exists())
    r = s.finestre_audio(wav, eventi_csv=csv7, riprendi=True)
    check('riconciliazione dopo guasto unlink', r['stato'] == 'completo' and not partial.exists())

    # 8. Finale e parziale differiscono: rifiuto, entrambi conservati.
    csv8 = p / 'differiscono.csv'
    with fail_state_once('completo'):
        try: s.finestre_audio(wav, eventi_csv=csv8)
        except OSError: pass
    partial, state = paths(csv8)
    final_bytes = csv8.read_bytes()
    partial.unlink(); partial.write_bytes(b'intestazione diversa\n')
    try:
        s.finestre_audio(wav, eventi_csv=csv8, riprendi=True); raise AssertionError('differenza accettata')
    except ValueError as e:
        check('finale/parziale diversi rifiutati', 'differiscono' in str(e))
    check('differenza: entrambi conservati', csv8.read_bytes() == final_bytes and partial.read_bytes() == b'intestazione diversa\n')

    # 9. Hash nel checkpoint non concorda: rifiuto, entrambi conservati.
    csv9 = p / 'hash-diverso.csv'
    with fail_state_once('completo'):
        try: s.finestre_audio(wav, eventi_csv=csv9)
        except OSError: pass
    partial, state = paths(csv9)
    data = state_of(csv9); data['csv_sha256'] = '0' * 64
    state.write_text(json.dumps(data), encoding='utf-8')
    try:
        s.finestre_audio(wav, eventi_csv=csv9, riprendi=True); raise AssertionError('hash diverso accettato')
    except ValueError as e:
        check('hash checkpoint diverso rifiutato', 'Hash' in str(e))
    check('hash diverso: entrambi conservati', csv9.exists() and partial.exists())

    # 10. Checkpoint incompatibile (parametri diversi): rifiuto.
    try:
        s.finestre_audio(wav, secondi=0.5, eventi_csv=csv9, riprendi=True); raise AssertionError('incompatibile accettato')
    except ValueError as e:
        check('checkpoint incompatibile rifiutato', 'incompatibile' in str(e))

    # 11. Finale preesistente senza stato: provenienza non verificabile.
    csv11 = p / 'preesistente.csv'
    csv11.write_text('non toccare\n', encoding='utf-8')
    try:
        s.finestre_audio(wav, eventi_csv=csv11, riprendi=True); raise AssertionError('preesistente accettato')
    except FileExistsError as e:
        check('finale senza stato rifiutato in ripresa', 'provenienza' in str(e))
    check('finale preesistente intatto', csv11.read_text(encoding='utf-8') == 'non toccare\n')

    # 12. Finale appare durante os.link con contenuto diverso: no sovrascrittura.
    csv12 = p / 'concorrente.csv'
    def competing_link(src, dst):
        Path(dst).write_text('altro risultato\n', encoding='utf-8')
        raise FileExistsError('finale apparso')
    with patch.object(os, 'link', competing_link):
        try:
            s.finestre_audio(wav, eventi_csv=csv12); raise AssertionError('conflitto non propagato')
        except FileExistsError:
            pass
    partial, state = paths(csv12)
    try:
        s.finestre_audio(wav, eventi_csv=csv12, riprendi=True); raise AssertionError('concorrente accettato')
    except ValueError:
        check('finale concorrente diverso rifiutato in ripresa', True)
    check('finale concorrente e parziale conservati', csv12.read_text(encoding='utf-8') == 'altro risultato\n' and partial.exists())

    # 13. Interruzione durante analisi e ripresa dal parziale (regressione).
    csv13 = p / 'interrotto.csv'
    orig_blocks = sf.SoundFile.blocks
    def stop_after_one(self, *args, **kwargs):
        for i, b in enumerate(orig_blocks(self, *args, **kwargs)):
            if i == 1: raise KeyboardInterrupt
            yield b
    with patch.object(sf.SoundFile, 'blocks', stop_after_one):
        try:
            s.finestre_audio(wav, eventi_csv=csv13); raise AssertionError('interruzione non raggiunta')
        except KeyboardInterrupt:
            pass
    partial, state = paths(csv13)
    with partial.open('ab') as f: f.write(b'riga-incompleta')
    r = s.finestre_audio(wav, eventi_csv=csv13, riprendi=True)
    check('ripresa parziale interrotto', r['stato'] == 'completo' and r['finestre'] == 2 and csv13.read_bytes() == csv1.read_bytes())

print(f'TUTTI I TEST CSV SUPERATI: {len(PASS)} controlli')
