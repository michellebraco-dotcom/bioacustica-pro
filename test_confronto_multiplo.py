from pathlib import Path
from tempfile import TemporaryDirectory
import json,csv
from confronto_multiplo import compare_many
with TemporaryDirectory() as d:
    root=Path(d);folders=[]
    for n in range(3):
        f=root/('analisi'+str(n));f.mkdir();folders.append(f)
        events=[{'id':i+1,'duration_s':.2+i*.05,'centroid_hz':200+n*30+i*10,'bandwidth_hz':100,'peak_frequency_hz':180+n*30,'median_flatness':.1} for i in range(2)]
        (f/'eventi_dettaglio.json').write_text(json.dumps(events))
    r=compare_many(folders,root/'output')
    assert r['progetti']==3 and r['eventi']==6 and r['coppie']==12,r
    with (root/'output'/'tutte_le_coppie_eventi.csv').open() as fh:rows=list(csv.DictReader(fh))
    assert len(rows)==12 and all(x['progetto_a']!=x['progetto_b'] for x in rows)
    assert (root/'output'/'confronto_multiplo_accessibile.txt').is_file()
    try:compare_many([folders[0]],root/'no')
    except ValueError:pass
    else:raise AssertionError('Deve rifiutare un solo progetto')
print('TEST CONFRONTO MULTIPLO SUPERATO: 3 progetti, 6 eventi, 12 coppie, nessuna coppia interna.')
