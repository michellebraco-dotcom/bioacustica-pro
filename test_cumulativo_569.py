import tempfile,json,csv
from pathlib import Path
import numpy as np
import soundfile as sf
import bioacustica_ml as ml
from scientifico_564 import finestre_audio
with tempfile.TemporaryDirectory() as d:
 p=Path(d); rng=np.random.default_rng(42); rows=[]
 for k in range(2):
  for g in range(12):
   for i in range(3):
    rows.append(dict(id=f'{k}-{g}-{i}',label=str(k),group=f'{k}-{g}',path=f'{k}-{g}.wav',**{f:float(k*10+rng.normal(0,.1)) for f in ml.FEATURE_NAMES}))
 ml.write_csv(p/'features.csv',list(rows[0]),rows)
 model=ml.train_classifier(p/'features.csv',p/'model'); assert 'open_set' in model
 unknown=dict(rows[0]); unknown.update({f:1000 for f in ml.FEATURE_NAMES}); ml.write_csv(p/'unknown.csv',list(unknown),[unknown])
 mp=p/'model/modello_classificatore.json'; pred=ml.predict_classifier(mp,p/'unknown.csv',p/'pred.csv'); assert pred[0]['classe_proposta']=='sconosciuto'
 for key in ('scaler_mean','coefficients','intercepts'):
  bad=json.loads(mp.read_text()); bad.pop('open_set'); bad[key]=np.asarray(bad[key],float).tolist(); a=np.asarray(bad[key]); a.flat[0]=np.nan; bad[key]=a.tolist(); (p/'bad.json').write_text(json.dumps(bad))
  try: ml.predict_classifier(p/'bad.json',p/'unknown.csv',p/'bad.csv')
  except ValueError: pass
  else: raise AssertionError(key)
 sf.write(p/'silent.wav',np.zeros(8000*5),8000); r=finestre_audio(p/'silent.wav',limite=2,eventi_csv=p/'events.csv'); assert r['eventi_omessi']==3 and len(list(csv.reader(open(p/'events.csv'))))==6
print('Open-set operativo, modelli corrotti, esportazione integrale: OK')
