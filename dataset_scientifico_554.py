#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset bioacustico 5.5.4: acquisizione documentata e ML prudente.

ATTENZIONE: specie/etichette dell'archivio NON sono attestazioni di assenza di
altre specie. Dataset da collezione storica WHOI, per uso personale/accademico.
Download opzionale dal computer dell'utente, mai durante l'installazione.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, os, re, tempfile, zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf

WHOI_REPO='ivangtorre/watkins-marine-mammal-full-cuts'
WHOI_URL='https://huggingface.co/datasets/'+WHOI_REPO
WHOI_CREDIT='Watkins Marine Mammal Sound Database, Woods Hole Oceanographic Institution'
WHOI_TERMS='Uso personale/accademico non commerciale; non ridistribuire senza autorizzazione.'
DEFAULT_SPECIES=[
 'Megaptera novaeangliae', 'Tursiops truncatus', 'Physeter catodon',
]
COLUMNS=['path','label','group','start_s','end_s','source','record_id','date','site','license','sha256']

def atomic_csv(p, fields, rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile('w',encoding='utf-8',newline='',dir=p.parent,prefix='.temp_',delete=False) as f:
  tmp=Path(f.name);w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
 os.replace(tmp,p)

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def _safe_name(value):
 return re.sub('[^a-zA-Z0-9_-]+','_',value).strip('_')[:70] or 'record'

def _source_group(row):
 # Prudente: tutti i clip di stessa specie, luogo e giorno in stesso gruppo.
 # Non significa individuo/registrazione indipendente, ma evita date-site leakage.
 date=(row.get('observation_date') or '')[:10]
 loc=row.get('location') or {}
 names=(loc.get('name') or []) if isinstance(loc,dict) else []
 place=str(names[0]) if names else ''
 if not date or not place:return None
 return f"{date}|{place}".lower()

def fetch_watkins(out_dir, species=None, per_species=12, max_per_group=2, max_scanned=15248,
                  limit_mb=180):
 """Campiona file originali per specie da streaming HF; niente credenziali richieste.

Non si presenta come dataset di validazione indipendente. Le provenienze sono
conservate per tenere assieme file correlati nei fold.
"""
 try:
  from datasets import load_dataset, Audio
 except ImportError as e:
  raise RuntimeError('Libreria mancante: python3 -m pip install datasets soundfile') from e
 out=Path(out_dir).expanduser().resolve()
 if out.exists() and any(out.iterdir()):raise ValueError('La cartella di acquisizione esiste e non e vuota: non sovrascrivo.')
 out.mkdir(parents=True,exist_ok=True)
 wanted=set(species or DEFAULT_SPECIES)
 dataset=load_dataset(WHOI_REPO,split='train',streaming=True)
 dataset=dataset.cast_column('audio',Audio(decode=False))
 counts=Counter();groups=defaultdict(Counter);records=[];used=0;scanned=0
 for row in dataset:
  scanned+=1
  if scanned>max_scanned:break
  species_name=str(row.get('scientific_name') or '')
  if species_name not in wanted or counts[species_name]>=per_species:continue
  group=_source_group(row)
  if not group or groups[species_name][group]>=max_per_group:continue
  audio=row.get('audio') or {}
  raw=audio.get('bytes') if isinstance(audio,dict) else None
  if raw is None:
   # HF streaming spesso espone bytes; se punta a path, non scaricare URL arbitrari.
   continue
  if used+len(raw)>limit_mb*1024*1024:
   print('Quota dimensione dataset raggiunta, interrompo il download.')
   break
  try:
   data,fs=sf.read(io.BytesIO(raw),always_2d=True,dtype='float32')
   if fs<250 or len(data)<int(.2*fs):continue
   if not np.isfinite(data).all():continue
   # Solo ritaglio dei primi 12 secondi; le etichette sono a livello di clip.
   # Conservare eventuale nota su suoni misti e amplificazione non calibrata.
   data=data[:12*fs]
   path=out/'audio'/(_safe_name(species_name))
   path.mkdir(parents=True,exist_ok=True)
   rec=_safe_name(row.get('record_number') or f'{scanned:08d}')
   target=path/(rec+'.wav')
   if target.exists():continue
   sf.write(target,data,int(fs),subtype='PCM_16')
  except (OSError,ValueError,RuntimeError):continue
  groups[species_name][group]+=1;counts[species_name]+=1;used+=len(raw)
  records.append(dict(path=str(target.relative_to(out)),label=species_name,group=group,
       start_s='',end_s='',source=WHOI_URL,record_id=str(row.get('record_number') or ''),
       date=str(row.get('observation_date') or ''),site=group.split('|')[-1],
       license='WHOI personal/academic only; no commercial reuse',sha256=sha256(target)))
  print('Acquisito:',species_name,rec,'gruppo',group,flush=True)
  if all(counts[s]>=per_species for s in wanted):break
 atomic_csv(out/'catalogo_provenienza.csv',COLUMNS,records)
 info=dict(source_url=WHOI_URL,attribution=WHOI_CREDIT,usage_terms=WHOI_TERMS,
           species_requested=sorted(wanted),species_downloaded=dict(counts),
           groups_by_species={s:len(g) for s,g in groups.items()},records=len(records),
           scanned=scanned,bytes_source=used,
           warning='Etichette a livello di clip e metadati storici; rumori misti, date e localita incerti. Non validazione biologica indipendente.')
 (out/'stato_dataset.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 return info

def build_index(dataset_dir, output_dir):
 from bioacustica_ml import index_audio,read_csv
 dataset_dir=Path(dataset_dir).expanduser().resolve(strict=True)
 meta=read_csv(dataset_dir/'catalogo_provenienza.csv')
 if not meta:raise ValueError('Dataset vuoto')
 out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
 entries=[];group_classes=defaultdict(set);hashgroups=defaultdict(set)
 for r in meta:
  p=(dataset_dir/r['path']).resolve(strict=True)
  if dataset_dir not in p.parents:raise ValueError('Path esce dal dataset: '+str(p))
  if p.suffix.lower()!='.wav':raise ValueError('Solo WAV verificati')
  if sha256(p)!=r.get('sha256'):raise ValueError('SHA-256 non corrisponde: '+str(p))
  if not r['label'] or not r['group']:raise ValueError('Label e gruppo documentati richiesti')
  hashgroups[r['sha256']].add(r['group'])
  entries.append({'path':str(p),'label':r['label'],'group':r['group'],
                  'start_s':r.get('start_s',''),'end_s':r.get('end_s','')})
 if any(len(v)>1 for v in hashgroups.values()):raise ValueError('Stesso audio duplicato in gruppi diversi')
 inp=out/'entrate_verificate.csv'
 atomic_csv(inp,['path','label','group','start_s','end_s'],entries)
 table=out/'caratteristiche.csv'
 rows,issues=index_audio(inp,table)
 report={'files':len(entries),'indexed_segments':len(rows),'errors':issues,
         'classes':dict(Counter(r['label'] for r in entries)),
         'groups_by_class':{s:len({r['group'] for r in entries if r['label']==s}) for s in {r['label'] for r in entries}},
         'warning':'Segmenti in finestre fisse, non vocalizzazioni annotate: metriche CV stimano generalizzazione tra gruppi registrati, non verifica specie sul campo.'}
 (out/'stato_indicizzazione.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 return report

def train(index_dir, model_dir, minimum_groups=3):
 from bioacustica_ml import read_csv,train_classifier
 inp=Path(index_dir)/'caratteristiche.csv'
 rows=read_csv(inp)
 groups_by_class=defaultdict(set)
 for row in rows:groups_by_class[row['label']].add(row['group'])
 eligible={label for label,g in groups_by_class.items() if len(g)>=minimum_groups}
 if len(eligible)<2:
  raise ValueError(f'Modello specie BLOCCATO: almeno 2 specie con {minimum_groups} gruppi ciascuna. Disponibili: '+str({k:len(v) for k,v in groups_by_class.items()}))
 selected=[r for r in rows if r['label'] in eligible]
 out=Path(model_dir);out.mkdir(parents=True,exist_ok=True)
 table=out/'input_addestramento.csv'
 atomic_csv(table,list(selected[0]),selected)
 blob=train_classifier(table,out)
 # Critico: evitare il falso deployment automatico anche con CV alta.
 blob['deployment_enabled']=False
 blob['validation_status']='ESPLORATIVO - no test esterno con annotazione indipendente'
 blob['label_provenance']='Etichette clip storico WHOI, non verifica su rumori misti'
 (out/'modello_classificatore.json').write_text(json.dumps(blob,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 return json.loads((out/'validazione_ml.json').read_text(encoding='utf-8'))

def package_audio(dataset_dir, target_zip):
 """Solo zip privato per uso personale/accademico; vietato ridistribuire audio WHOI."""
 data=Path(dataset_dir).resolve(strict=True);dest=Path(target_zip)
 if dest.exists():raise ValueError('ZIP gia esistente, non sovrascrivo')
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(data.rglob('*')):
   if p.is_file():z.write(p,p.relative_to(data))
 return dest

def main():
 parser=argparse.ArgumentParser(description='Acquisizione, verifica e addestramento scientifico sperimentale 5.5.4')
 sub=parser.add_subparsers(dest='command',required=True)
 d=sub.add_parser('scarica',help='Scarica un campione WHOI, sul tuo Mac con Internet')
 d.add_argument('--dest',default='Dataset_Watkins_personale');d.add_argument('--per-specie',type=int,default=12)
 d.add_argument('--specie',nargs='+',default=DEFAULT_SPECIES)
 d.add_argument('--max-esaminate',type=int,default=15248)
 b=sub.add_parser('indicizza');b.add_argument('dataset');b.add_argument('--out',default='Indice_Watkins')
 t=sub.add_parser('addestra');t.add_argument('indice');t.add_argument('--out',default='Modello_5_5_4');t.add_argument('--gruppi-minimi',type=int,default=3)
 p=sub.add_parser('zip-audio');p.add_argument('dataset');p.add_argument('--out',default='Dataset_Watkins_uso_personale.zip')
 a=parser.parse_args()
 if a.command=='scarica':result=fetch_watkins(a.dest,a.specie,a.per_specie,max_scanned=a.max_esaminate)
 elif a.command=='indicizza':result=build_index(a.dataset,a.out)
 elif a.command=='addestra':result=train(a.indice,a.out,a.gruppi_minimi)
 else:result={'zip':str(package_audio(a.dataset,a.out))}
 print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__': main()


def interactive(input_fn=input, output=print):
 """Menu testuale accessibile: nessun download o modifica senza scelta esplicita."""
 output('DATASET SCIENTIFICO 5.5.4 - SPERIMENTALE')
 output('Il database Watkins consente solo uso personale/accademico non commerciale.')
 while True:
  output('1. Scarica audio WHOI sul mio computer (richiede Internet e spazio su disco)')
  output('2. Verifica e indicizza un dataset annotato')
  output('3. Addestra un classificatore esplorativo con gruppi separati')
  output('4. Prepara ZIP privato dei campioni')
  output('0. Torna al menu principale')
  choose=input_fn('Scelta: ').strip()
  if choose=='0':return 0
  try:
   if choose=='1':
    output('ATTENZIONE: il server potrebbe trasferire grandi quantita di dati anche per pochi clip.')
    if input_fn('Confermi di voler scaricare? scrivi SI: ').strip()!='SI':continue
    dest=input_fn('Nuova cartella destinazione: ').strip() or 'Dataset_Watkins_personale'
    result=fetch_watkins(dest)
   elif choose=='2':
    data=input_fn('Percorso cartella dataset con catalogo_provenienza.csv: ').strip()
    out=input_fn('Cartella nuova indice: ').strip() or 'Indice_Watkins'
    result=build_index(data,out)
   elif choose=='3':
    inp=input_fn('Percorso cartella indice con caratteristiche.csv: ').strip()
    out=input_fn('Cartella nuovo modello: ').strip() or 'Modello_Watkins'
    result=train(inp,out)
   elif choose=='4':
    inp=input_fn('Percorso cartella dataset: ').strip()
    out=input_fn('Percorso ZIP privato: ').strip() or 'Dataset_Watkins_uso_personale.zip'
    result={'zip':str(package_audio(inp,out))}
   else:
    output('Scelta non valida.');continue
   output(json.dumps(result,indent=2,ensure_ascii=False))
  except (OSError,RuntimeError,ValueError,ImportError) as exc:
   output('Operazione non completata: '+str(exc))
