from pathlib import Path
from tempfile import TemporaryDirectory
from rapporto_unificato import create
with TemporaryDirectory() as td:
    root=Path(td);ml=root/'Intelligenza_acustica_3_0';ml.mkdir()
    (root/'rapporto_accessibile.txt').write_text('Quattro eventi',encoding='utf-8')
    (ml/'eventi_da_analizzare.csv').write_text('path,start_s,end_s,group,label\na.wav,0,1,g,\na.wav,2,3,g,\n',encoding='utf-8')
    (ml/'caratteristiche_eventi.csv').write_text('path,start_s\na.wav,0\n',encoding='utf-8')
    out=create(root);text=out.read_text(encoding='utf-8')
    assert 'Quattro eventi' in text and 'Differenza numerica: 1' in text
    assert create(root)==out
print('TEST RAPPORTO UNIFICATO SUPERATO')
