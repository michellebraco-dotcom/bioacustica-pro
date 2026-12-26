#!/usr/bin/env python3
"""Test senza Internet: resume, quote, download WAV originale, integrity, ML grouped."""
import io
from pathlib import Path
import tempfile
import json
import numpy as np
import soundfile as sf
from dataset_scientifico_555 import collect, verify, summarize, parse_group
from dataset_scientifico_554 import build_index, train

def fake(row_id, label, group_id):
    fs=4000; t=np.arange(fs*2)/fs
    x=.09*np.sin(2*np.pi*(110 + row_id*23 + (label=='B')*340)*t)
    x+=np.random.default_rng(row_id).normal(0,.0001,len(t))
    b=io.BytesIO(); sf.write(b, x, fs, format='WAV', subtype='PCM_24')
    return {'scientific_name':label,'record_number':f'560010{row_id:02d}',
            'observation_date':f'2020-01-{group_id+1:02d}',
            'location':{'name':[f'Location {label}']},
            'audio':{'bytes':b.getvalue()},'note':'test offline'}

assert parse_group({'observation_date':'','record_number':'56001001','location':{'name':[]}})[1]=='record_prefix_inferred_unverified'
assert parse_group({'observation_date':'','record_number':'x'})[0] is None
rows=[fake(i,'A' if i%2==0 else 'B',i//2) for i in range(8)]
with tempfile.TemporaryDirectory(prefix='bio555_suite_') as d:
    root=Path(d);ds=root/'ds'
    kwargs=dict(rows_provider=rows,pinned_revision='a'*40,per_species=4,max_total=8,
                max_scanned=8,max_mb=10,max_per_group=2)
    run1=collect(ds,batch=3,**kwargs)
    assert run1['files']==3 and run1['acquisiti_questo_lotto']==3,run1
    run2=collect(ds,batch=3,**kwargs)
    assert run2['files']==6 and run2['acquisiti_questo_lotto']==3,run2
    run3=collect(ds,batch=3,**kwargs)
    assert run3['files']==8 and run3['acquisiti_questo_lotto']==2,run3
    run4=collect(ds,batch=3,**kwargs)
    assert run4['files']==8 and run4['acquisiti_questo_lotto']==0,run4
    v=verify(ds)
    assert v['verificati']==8 and set(v['specie'])=={'A','B'}
    for f in (ds/'audio').glob('*.wav'):
        assert sf.info(f).subtype=='PCM_24','Original sample depth must be preserved'
    try:
        collect(ds,batch=3,max_total=7,**{k:v for k,v in kwargs.items() if k!='max_total'})
        raise AssertionError('Altered config accepted')
    except ValueError as exc: assert 'Parametri' in str(exc),str(exc)
    idx=build_index(ds,root/'index')
    assert idx['files']==8, idx
    result=train(root/'index',root/'model')
    assert result['grouped_folds']==3,result
    assert json.loads((root/'model/modello_classificatore.json').read_text())['deployment_enabled'] is False
    file=next((ds/'audio').glob('*.wav'))
    file.write_bytes(file.read_bytes()+b'CORRUPTION')
    try: verify(ds);raise AssertionError('Corrupted file accepted')
    except ValueError as exc:assert 'SHA-256' in str(exc),str(exc)
with tempfile.TemporaryDirectory(prefix='bio555_interruption_') as d:
    root=Path(d);ds=root/'ds'
    kw=dict(rows_provider=rows,pinned_revision='a'*40,per_species=4,max_total=8,
                max_scanned=8,max_mb=10,max_per_group=2)
    def broken():
        yield rows[0]
        yield rows[1]
        raise OSError('Interruzione simulata')
    try:
        collect(ds,batch=5,rows_provider=broken(),**{k:v for k,v in kw.items() if k!='rows_provider'})
        raise AssertionError('Expected simulated error')
    except OSError:pass
    assert summarize(ds)['files']==2
    # interrupted stream replay must reach item 3 and never duplicate 1,2.
    result=collect(ds,batch=6,**kw)
    assert result['files']==8,result
    assert verify(ds)['verificati']==8
print('5.5.5: TEST OFFLINE superati: 3 lotti, resume, WAV 24bit, hash, gruppi, modello, interruzione.')
