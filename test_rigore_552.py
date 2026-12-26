"""Controlli mirati 5.5.2 per i rischi scientifici riscontrati nei 5 audio.
Non e' validazione di riconoscimento biologico.
"""
import tempfile, json, csv
from pathlib import Path
import numpy as np
import soundfile as sf
from confronto_multiplo import compare_many
from laboratorio_bioacustica_pro import load_audio,analyze_audio,flat_top_percent,summarize_pitch

def ev(i=1, clipped=0.):
    return {'id':i,'duration_s':.20,'centroid_hz':220,'bandwidth_hz':50,'peak_frequency_hz':220,'median_flatness':.15,'clipped_percent':clipped}

with tempfile.TemporaryDirectory(prefix='rigore552_') as t:
    base=Path(t)
    # SAME sampling across 2 recordings: only these may form a cross-recording cluster
    dirs=[]
    for label,fs,clip in [('a',5000,0),('b',5000,2.5),('c',8000,0),('d',None,0)]:
        p=base/label;p.mkdir();dirs.append(p)
        (p/'eventi_dettaglio.json').write_text(json.dumps([ev(1,clip),ev(2,0)]))
        (p/'parametri_e_provenienza.json').write_text(json.dumps({'events_initial':2,'sample_rate_hz':fs,'clipping_percent':0.0}))
    r=compare_many(dirs,base/'comparison')
    assert r['eventi']==8 and r['eventi_esclusi']==1, r
    assert r['gruppi_cluster']==1, r
    with (base/'comparison'/'raggruppamenti_esplorativi.csv').open() as handle: clusters=list(csv.DictReader(handle))
    assert clusters and all(row['campionamento_hz']=='5000' for row in clusters),clusters
    assert all(row['progetto'] in {str(dirs[0]),str(dirs[1])} for row in clusters),clusters
    assert any('evento con saturazione digitale' in x['motivo'] for x in json.loads((base/'comparison'/'confronto_multiplo.json').read_text())['esclusioni'])
    assert all(not (r['progetto_a']==str(dirs[0]) and r['progetto_b']==str(dirs[2])) for r in json.loads((base/'comparison'/'confronto_multiplo.json').read_text())['coppie_campionamento_omogeneo'])
    fs=8000;t=np.arange(fs*2)/fs
    clean=.3*np.sin(2*np.pi*120*t)
    # use PCM16 to make per-event near-full-scale clipping observable.
    good=base/'clean.wav';bad=base/'clipped.wav'
    sf.write(good,clean,fs,subtype='PCM_16')
    sf.write(bad,np.clip(clean*7,-1,1),fs,subtype='PCM_16')
    a=load_audio(good);b=load_audio(bad)
    outgood,rg=analyze_audio(a,output_root=base/'analyses',save_audio=False,bootstrap_reps=30,max_frames=12)
    outbad,rb=analyze_audio(b,output_root=base/'analyses',save_audio=False,bootstrap_reps=30,max_frames=12)
    assert rg and rb
    assert all('clipped_percent' in row and 'event_quality' in row for row in rg+rb)
    assert any(row['clipped_percent'] >= 1 for row in rb),rb
    meta=json.loads((outbad/'parametri_e_provenienza.json').read_text())
    assert meta['global_pitch_summary']['status']=='non_interpretabile_saturazione',meta['global_pitch_summary']
    assert isinstance(meta['global_pitch_raw_summary'],dict)
    with (outbad/'eventi.csv').open() as h:
        cols=csv.DictReader(h).fieldnames
        assert 'clipping_evento_percento' in cols and 'qualita_evento' in cols,cols
    c=compare_many([outgood,outbad],base/'comparison_real')
    assert c['eventi_esclusi']>=1,c
    # Abbassare il volume di un segnale clippato NON ricostruisce le creste perse.
    reduced=base/'clipped_ridotto.wav'
    sf.write(reduced,np.clip(clean*7,-1,1)*.5,fs,subtype='PCM_24')
    reduced_audio=load_audio(reduced)
    assert reduced_audio.clipped_percent==0.0,reduced_audio.clipped_percent
    assert flat_top_percent(reduced_audio.samples)>1.0
    out_reduced,er=analyze_audio(reduced_audio,output_root=base/'analyses',save_audio=False,bootstrap_reps=30,max_frames=12)
    reduced_meta=json.loads((out_reduced/'parametri_e_provenienza.json').read_text())
    assert reduced_meta['global_pitch_summary']['status']=='non_interpretabile_saturazione'
    assert reduced_meta['flat_top_percent']>=1.0
    # 4/70 finestre possono essere somiglianze casuali, non una F0 globale.
    sparse=[{'candidate_f0':200.} if i<4 else {'candidate_f0':None} for i in range(70)]
    assert summarize_pitch(sparse)['status']=='non_determinabile'
    # Una serie stabile e ben rappresentata deve rimanere candidata.
    dense=[{'candidate_f0':200.} if i<22 else {'candidate_f0':None} for i in range(70)]
    assert summarize_pitch(dense)['status']=='candidata_coerente_non_validata' 
print('TEST RIGORE 5.5.2 SUPERATO - saturazione singolo evento, F0 non interpretabile, cluster omogenei')
