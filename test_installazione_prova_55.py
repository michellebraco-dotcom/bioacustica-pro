#!/usr/bin/env python3
"""Test installatore isolato e catalogo campioni, nessuna richiesta di rete."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,json,hashlib
root=Path(__file__).parent
with TemporaryDirectory(prefix='bio55_install_test_') as td:
 dest=Path(td)/'VersioneProva'
 res=subprocess.run([sys.executable,str(root/'prepara_versione_55_sicura.py'),'--dest',str(dest)],capture_output=True,text=True,timeout=40)
 assert res.returncode==0,(res.stdout,res.stderr)
 assert (dest/'laboratorio_bioacustica_pro.py').is_file()
 assert (dest/'MANIFEST.json').is_file(),'Catalogo campioni assente'
 assert (dest/'IMPRONTE_INSTALLAZIONE_55.json').is_file()
 assert not (dest/'installa_sicuro.py').exists(),'Installatore storico non deve essere distribuito'
 copied=json.loads((dest/'IMPRONTE_INSTALLAZIONE_55.json').read_text())
 assert 'MANIFEST.json' in copied
 for name,digest in copied.items():
  assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest,name
 catalog=subprocess.run([sys.executable,str(dest/'scarica_campioni.py'),'--list'],capture_output=True,text=True,timeout=20)
 assert catalog.returncode==0,catalog.stderr
 assert 'delfino' in catalog.stdout or 'capodoglio' in catalog.stdout,catalog.stdout
 again=subprocess.run([sys.executable,str(root/'prepara_versione_55_sicura.py'),'--dest',str(dest)],capture_output=True,text=True,timeout=20)
 assert again.returncode!=0,'Non deve sovrascrivere installazioni esistenti'
print('TEST INSTALLATORE 5.5 SUPERATO: copia isolata, SHA-256, MANIFEST, elenco audio, nessuna sovrascrittura')
