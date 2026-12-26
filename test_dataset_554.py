#!/usr/bin/env python3
"""Test offline, controlli sicurezza dataset e training senza fuga tra gruppi."""
from pathlib import Path
import tempfile,csv,sys
import numpy as np
import soundfile as sf
from dataset_scientifico_554 import atomic_csv,sha256,build_index,train,COLUMNS,_source_group
from bioacustica_ml import read_csv
assert _source_group({'observation_date':'2020-01-01','location':{'name':['A']},'scientific_name':'specie1'}) == _source_group({'observation_date':'2020-01-01','location':{'name':['A']},'scientific_name':'specie2'})
assert _source_group({'location':{'name':['A']}}) is None
with tempfile.TemporaryDirectory(prefix='bio554_') as temp:
 root=Path(temp);ds=root/'dataset';ds.mkdir();rows=[]
 fs=4000;t=np.arange(2*fs)/fs
 for name in ('a','b'):
  for g in range(4):
   x=.05*np.sin(2*np.pi*(150+g*10)*t) if name=='a' else .08*np.random.default_rng(10+g).normal(size=len(t))
   f=ds/(f'{name}{g}.wav');sf.write(f,x,fs)
   rows.append(dict(path=f.name,label=name,group=f'sito{g}_{name}',start_s='',end_s='',source='sintetico',record_id=f.stem,date='',site='',license='sintetico',sha256=sha256(f)))
 atomic_csv(ds/'catalogo_provenienza.csv',COLUMNS,rows)
 info=build_index(ds,root/'indici');assert info['files']==8,info
 res=train(root/'indici',root/'model');assert res['grouped_folds']==3,res
 import json
 model=json.loads((root/'model/modello_classificatore.json').read_text())
 assert model['deployment_enabled'] is False
 assert 'ESPLORATIVO' in model['validation_status']
 rec=read_csv(root/'model/predizioni_cv.csv');assert len(rec)==len(read_csv(root/'indici/caratteristiche.csv'))
 # Eseguire train con gruppo insufficiente deve fallire senza accuracy.
 rows2=[r for r in rows if r['group'] not in {'sito0_a','sito1_a'}]
 atomic_csv(ds/'catalogo_provenienza.csv',COLUMNS,rows2)
 bad=build_index(ds,root/'indici2');assert bad['files']==6
 try:train(root/'indici2',root/'model2');raise AssertionError('Training non bloccato')
 except ValueError as e:assert 'BLOCCATO' in str(e),e
 # Alterazione WAV: hash non combacia e viene fermata.
 sf.write(ds/'a2.wav',np.zeros(len(t)),fs)
 try:build_index(ds,root/'indici3');raise AssertionError('Integrita non verificata')
 except ValueError as e:assert 'SHA-256' in str(e),e
print('TEST 5.5.4: validazione gruppi, model JSON sicuro, nessun deployment, hash e soglia minima OK')
