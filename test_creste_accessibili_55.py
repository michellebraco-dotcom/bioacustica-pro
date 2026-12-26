from pathlib import Path
from tempfile import TemporaryDirectory
from descrizione_creste_accessibile import describe
from rapporto_unificato import create
with TemporaryDirectory() as td:
 p=Path(td)
 assert 'Nessun dato' in describe(p)
 (p/'creste_spettrali.csv').write_text('evento,traccia,inizio_s,fine_s,frequenza_iniziale_hz,frequenza_finale_hz,frequenza_mediana_hz,pendenza_hz_secondo\n1,3,1,3,120,180,150,30\n1,4,4,5,200,150,170,-50\n',encoding='utf8')
 d=describe(p)
 assert 'crescente' in d and 'decrescente' in d and 'cresta 3' in d
 out=create(p).read_text(encoding='utf8')
 assert 'CRESTE SPETTRALI - DESCRIZIONE ACCESSIBILE' in out and '120.0 a 180.0 Hz' in out
print('TEST CRESTE ACCESSIBILI SUPERATO')
