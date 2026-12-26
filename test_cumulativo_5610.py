"""Regressioni riproducibili con dati esclusivamente sintetici."""
from pathlib import Path
import tempfile,json,csv
import numpy as np
import soundfile as sf
from scientifico_564 import finestre_audio
from somiglianze_5610 import candidati_audio,esporta_candidati
import bioacustica_ml as ml

with tempfile.TemporaryDirectory() as d:
    p=Path(d); audio=p/'audio';audio.mkdir()
    t=np.arange(96000*3)/96000; rng=np.random.default_rng(42)
    a=.6*np.sin(2*np.pi*24000*t)
    b=.5*a+.025*rng.standard_normal(len(t))
    c=.6*np.sin(2*np.pi*12000*t)
    for name,x in [('a',a),('b',b),('c',c)]:
        sf.write(audio/(name+'.wav'),np.column_stack([np.zeros_like(x),x]),96000,subtype='FLOAT')
    full=candidati_audio(audio)
    cp=p/'test.sqlite3'
    runs=0
    while True:
        r=candidati_audio(audio,limite=2,checkpoint=cp);runs+=1
        if r['stato']=='completo':break
        assert r['stato']=='parziale_riprendibile' and runs<10
    assert runs==5 and r['candidati']==full['candidati']==[dict(file_a='a.wav',file_b='b.wav',finestre_simili=9)]
    assert r['finestre_canale']==full['finestre_canale']==9
    esporta_candidati(cp,p/'coppie.csv')
    assert list(csv.DictReader((p/'coppie.csv').open()))[0]['stato_catalogo']=='completo'
    try: candidati_audio(audio,soglia=.90,checkpoint=cp)
    except ValueError: pass
    else: raise AssertionError('checkpoint incompatibile accettato')
    sf.write(audio/'c.wav',a,96000,subtype='FLOAT')
    try:candidati_audio(audio,checkpoint=cp)
    except ValueError:pass
    else:raise AssertionError('catalogo modificato accettato')
    sf.write(p/'anomalia.wav',np.r_[np.zeros(8000),np.full(8000,np.nan)],8000,subtype='FLOAT')
    try:finestre_audio(p/'anomalia.wav',eventi_csv=p/'errore.csv')
    except ValueError:pass
    else:raise AssertionError('NaN accettato')
    assert not (p/'errore.csv').exists()
    assert (p/'errore.csv.parziale').exists()
    status=json.loads((p/'errore.csv.stato.json').read_text())
    assert status['stato']=='interrotto' and status['finestre_confermate']==1 and status['eventi_confermati']==1
    sf.write(p/'silenzio.wav',np.zeros(16000),8000)
    s=finestre_audio(p/'silenzio.wav',eventi_csv=p/'ok.csv')
    assert s['stato']=='completo' and not (p/'ok.csv.parziale').exists()
    assert json.loads((p/'ok.csv.stato.json').read_text())['stato']=='completo'
    try:finestre_audio(p/'silenzio.wav',eventi_csv=p/'ok.csv')
    except FileExistsError:pass
    else:raise AssertionError('sovrascrittura')
    from unittest.mock import patch
    original=sf.SoundFile.blocks
    def stop_after_one(self,*args,**kwargs):
        for i,b in enumerate(original(self,*args,**kwargs)):
            if i==1: raise KeyboardInterrupt
            yield b
    with patch.object(sf.SoundFile,'blocks',stop_after_one):
        try:finestre_audio(p/'silenzio.wav',eventi_csv=p/'ripresa.csv')
        except KeyboardInterrupt:pass
        else:raise AssertionError('interruzione simulata non raggiunta')
    # Simula byte non confermati dopo un arresto improvviso.
    with (p/'ripresa.csv.parziale').open('ab') as f:f.write(b'riga-incompleta')
    resumed=finestre_audio(p/'silenzio.wav',eventi_csv=p/'ripresa.csv',riprendi=True)
    assert resumed['finestre']==2 and resumed['finestre_con_avvisi']==2
    assert (p/'ripresa.csv').read_bytes()==(p/'ok.csv').read_bytes()
    rows=[]
    for k in range(3):
        for g in range(20):
            for i in range(3):
                rows.append(dict(id=f'{k}-{g}-{i}',label=str(k),group=f'{k}-{g}',path=f'{k}-{g}.wav',
                    **{f:float(k*10+rng.normal(0,.15)) for f in ml.FEATURE_NAMES}))
    ml.write_csv(p/'features.csv',list(rows[0]),rows)
    model=ml.train_classifier(p/'features.csv',p/'model')
    report=json.loads((p/'model/validazione_open_set.json').read_text())
    a,c,tg=map(set,[report['gruppi_train'],report['gruppi_calibrazione'],report['gruppi_test_id']])
    assert not (a&c or a&tg or c&tg)
    test=[r for r in rows if r['group'] in tg]
    ml.write_csv(p/'test.csv',list(rows[0]),test)
    res=ml.predict_classifier(p/'model/modello_classificatore.json',p/'test.csv',p/'pred.csv')
    accepted=[(r,q) for r,q in zip(test,res) if q['classe_proposta']!='sconosciuto']
    assert len(accepted)/len(test)==report['copertura']
    assert sum(r['label']==q['classe_proposta'] for r,q in accepted)/len(test)==report['accuratezza_noti_inclusi_rifiuti']
    bad=json.loads(json.dumps(model));bad['open_set']['distance']=float('nan')
    (p/'bad.json').write_text(json.dumps(bad))
    try:ml.predict_classifier(p/'bad.json',p/'test.csv',p/'badpred.csv')
    except ValueError:pass
    else:raise AssertionError('Gate corrotto')
    print('Gate operativo sintetico:',{k:report[k] for k in ('n_noti','gruppi_test','rifiuto_noti','copertura','accuratezza_accettati','accuratezza_noti_inclusi_rifiuti')})
    print('Ripresa catalogo, rumore, ultrasuoni, CSV interrotto, stato completo, no sovrascrittura: OK')
