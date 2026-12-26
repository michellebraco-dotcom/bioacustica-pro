"""Superamento dei precedenti limiti di corrispondenze con catalogo sintetico."""
import tempfile,time
from pathlib import Path
import numpy as np
import soundfile as sf
from somiglianze_5610 import candidati_audio
from scientifico_564 import audit_parquet
import pyarrow as pa
import pyarrow.parquet as pq

with tempfile.TemporaryDirectory() as d:
    p=Path(d); audio=p/'audio';audio.mkdir()
    t=np.arange(1000*450)/1000
    x=.3*np.sin(2*np.pi*200*t)
    sf.write(audio/'a.wav',x,1000,subtype='FLOAT')
    sf.write(audio/'b.wav',x,1000,subtype='FLOAT')
    start=time.monotonic()
    r=candidati_audio(audio,limite=600,checkpoint=p/'index.sqlite3')
    assert r['stato']=='parziale_riprendibile'
    r=candidati_audio(audio,limite=600,checkpoint=p/'index.sqlite3')
    assert r['stato']=='completo' and r['finestre_canale']==900
    assert r['candidati']==[dict(file_a='a.wav',file_b='b.wav',finestre_simili=202500)]
    print('202500 corrispondenze, 900 firme, checkpoint su disco; secondi:',round(time.monotonic()-start,3),'byte:',(p/'index.sqlite3').stat().st_size)
    # Parquet reale come formato, ma dati artificiali, non Watkins.
    pq.write_table(pa.table({'specie':['a',None,'b'],'gruppo':[1,1,2]}),p/'test.parquet',row_group_size=1)
    result=audit_parquet(p/'test.parquet',['specie','gruppo'])
    assert result['righe_lette']==3 and result['valori_nulli']=={'specie':1,'gruppo':0}
    print('Audit Parquet sintetico: OK')
