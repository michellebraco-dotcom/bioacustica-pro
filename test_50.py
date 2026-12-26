import tempfile,json,sqlite3
from pathlib import Path
import numpy as np,soundfile as sf
from ricerca_estesa import ltsa,locate_array,review_annotations,third_octave,validate_probabilities
with tempfile.TemporaryDirectory() as t:
 p=Path(t);fs=8000;n=16000;x=np.sin(2*np.pi*400*np.arange(n)/fs)
 sf.write(p/'a.wav',x,fs)
 assert ltsa(p/'a.wav',p/'ltsa',1,512).exists()
 assert third_octave(p/'a.wav',p/'third.csv').exists()
 (p/'prob.csv').write_text('truth,probability\n0,0.1\n1,0.9\n',encoding='utf-8')
 assert validate_probabilities(p/'prob.csv',p/'pr.json')['brier']<.02
 con=sqlite3.connect(p/'db.sqlite');con.execute('CREATE TABLE annotations (audio TEXT,start REAL,end REAL,label TEXT,annotator TEXT)');con.executemany('INSERT INTO annotations VALUES (?,?,?,?,?)',[('a',0,1,'whistle','A'),('a',0,1,'whistle','B')]);con.commit();con.close()
 assert review_annotations(p/'db.sqlite',p/'review.json')==1
 geom=[[0,0],[1,0],[0,1]];(p/'geom.json').write_text(json.dumps({'positions_m':geom}))
 y=np.stack([x,x,x],axis=1);sf.write(p/'multi.wav',y,fs)
 try:locate_array(p/'multi.wav',p/'geom.json',p/'loc.json')
 except ValueError as e:assert 'Ritardi nulli' in str(e)
 else:raise AssertionError('zero delay should be rejected')
print('TEST 5.0 OK')
