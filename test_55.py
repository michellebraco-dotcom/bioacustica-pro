from pathlib import Path
from tempfile import TemporaryDirectory
from ricerca_vocalizzi_55 import *
from riconoscimento_vocalizzi_54 import extract
base=Path(__file__).parent
r=extract(base/'balena_campione_test.wav'); ev=r['eventi'];assert len(ev)>0
assert len(group_events(ev,min(3,len(ev)))['gruppi'])==len(ev)
assert sum(len(s['eventi']) for s in sequences(ev))==len(ev)
assert temporal_trends(ev)['eventi']==len(ev)
assert compare_periods([r])['registrazioni'][0]['eventi']==len(ev)
with TemporaryDirectory() as d:
    csv=Path(d)/'annotazioni.csv';annotations_template(ev,csv)
    assert len(read_annotations(csv))==len(ev)
    try:annotations_template(ev,csv);assert False
    except FileExistsError:pass
    txt=Path(d)/'rapporto.txt';save_accessible_report({'risultati':temporal_trends(ev)},txt)
    assert 'ESPLORATIVO' in txt.read_text()
    try:save_accessible_report({},txt);assert False
    except FileExistsError:pass
print('TEST 5.5 SUPERATO - eventi:',len(ev))
