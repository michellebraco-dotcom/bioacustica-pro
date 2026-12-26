import tempfile,csv
from pathlib import Path
import numpy as np,soundfile as sf
from ricerca_integrata import archive,search_archive,annotate,export_annotations,long_term,calibrated_levels,localize_pair,validate_labels
with tempfile.TemporaryDirectory() as t:
 p=Path(t);fs=8000;tt=np.arange(fs*2)/fs
 a=np.column_stack([np.sin(2*np.pi*440*tt)*.1,np.sin(2*np.pi*440*tt)*.1]);audio=p/'test.wav';sf.write(audio,a,fs)
 db=p/'archive.sqlite';r=archive(db,p);assert r['indicizzate']==1
 assert len(search_archive(db,'test'))==1
 assert annotate(db,audio,.1,.4,'tono','ricercatrice')==1
 assert export_annotations(db,p/'annotazioni.csv')==1
 assert long_term(audio,p/'monitoraggio').exists()
 assert calibrated_levels(audio,p/'livelli').exists()
 assert calibrated_levels(audio,p/'calibrati',2.0).exists()
 assert abs(localize_pair(audio,p/'tdoa.json',1.0)['ritardo_s'])<.001
 with (p/'labels.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['truth','prediction']);w.writerow(['a','a']);w.writerow(['b','a'])
 assert 'Balanced accuracy' in validate_labels(p/'labels.csv',p/'metriche.txt')
 print('4.9: prove archivio, annotazioni, monitoraggio, calibrazione, TDOA e metriche SUPERATE')
