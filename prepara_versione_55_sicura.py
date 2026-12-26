#!/usr/bin/env python3
"""Prepara la prova 5.6.10 in cartella NUOVA; non modifica installazioni esistenti."""
from pathlib import Path
import argparse, hashlib, json, shutil, sys, tempfile
ROOT=Path(__file__).resolve().parent
EXCLUDE={'installa_sicuro.py','prepara_versione_55_sicura.py','collaudo_completo_55.py'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dest',type=Path,default=Path.home()/'Documents/Bioacustica/Versioni/Bioacustica_5_6_10_Prova');args=ap.parse_args()
 dest=args.dest.expanduser().resolve();stable=(Path.home()/'Documents/Bioacustica/Programma').resolve()
 if dest==stable or stable in dest.parents:raise SystemExit('ERRORE: destinazione coincide con la versione stabile o si trova al suo interno')
 if dest.exists():raise SystemExit('La destinazione esiste gia. Non sovrascrivo: '+str(dest))
 # Includi risorse essenziali (in particolare MANIFEST.json usato da scarica_campioni.py).
 # Anche le prove isolate ora restano ordinate: solo moduli e risorse runtime.
 files=[p for p in ROOT.iterdir() if p.is_file() and
        ((p.suffix=='.py' and not p.name.startswith('test_') and p.name not in EXCLUDE
          and p.name!='gestore_aggiornamenti_557.py')
         or p.name=='MANIFEST.json'
         or (p.suffix.lower()=='.csv' and p.name.startswith('MODELLO_')))]
 if not (ROOT/'laboratorio_bioacustica_pro.py').exists():raise SystemExit('Modulo principale mancante')
 if not files:raise SystemExit('Pacchetto vuoto')
 # Controllo integrita della distribuzione di origine, non solo della copia.
 impronte_file=ROOT/'IMPRONTE_SHA256.json'
 if not impronte_file.is_file():raise SystemExit('ERRORE: registro SHA-256 mancante')
 expected=json.loads(impronte_file.read_text(encoding='utf-8'))
 for name,sha in expected.items():
  src=ROOT/name
  if not src.is_file() or digest(src)!=sha:
   raise SystemExit('ERRORE: integrita della distribuzione fallita: '+name)
 for src in ROOT.iterdir():
  if src.is_file() and src.name!='IMPRONTE_SHA256.json' and src.name not in expected:
   raise SystemExit('ERRORE: file non registrato nel catalogo SHA-256: '+src.name)
 import ast
 for source in files:
  if source.suffix=='.py':
   ast.parse(source.read_text(encoding='utf-8'),filename=str(source))
 dest.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.bio55_prepara_',dir=dest.parent) as temp:
  stage=Path(temp)
  for src in files:
   shutil.copy2(src,stage/src.name)
   if digest(src)!=digest(stage/src.name):raise RuntimeError('Copia non verificata: '+src.name)
  (stage/'IMPRONTE_INSTALLAZIONE_55.json').write_text(json.dumps({p.name:digest(p) for p in files},indent=2),encoding='utf-8')
  stage.rename(dest)
 print('VERSIONE 5.6.10 PREPARATA SENZA MODIFICARE LA VERSIONE STABILE:',dest)
 print('ATTENZIONE: versione sperimentale; non ancora validata con VoiceOver/NVDA e dati biologici annotati')
 print('Per copiare progetti iCloud scegli nel menu RISULTATI E PROGETTI > Copia progetti da iCloud a Documenti.')
 print('ATTENZIONE: l’installazione non copia automaticamente i dati da iCloud.')
 print('AVVIO: ',sys.executable,repr(str(dest/'laboratorio_bioacustica_pro.py')))
if __name__=='__main__':main()
