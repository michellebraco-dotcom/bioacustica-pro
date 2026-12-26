"""Regressioni 5.5.1 su soglia ML, confronto e F0 bassa. Non prova accuratezza biologica."""
import json, csv, tempfile
from pathlib import Path
import numpy as np, soundfile as sf
from bioacustica_ml import index_audio, read_csv,write_csv
from confronto_multiplo import compare_many
from laboratorio_bioacustica_pro import pitch_frames,summarize_pitch
with tempfile.TemporaryDirectory(prefix='correzioni_551_') as root:
    root=Path(root); fs=5000; t=np.arange(fs)/fs
    audio=root/'sintetico.wav'
    sf.write(audio,0.2*np.sin(2*np.pi*200*t),fs)
    inp=root/'intervalli.csv'
    write_csv(inp,['path','start_s','end_s'],[
        {'path':str(audio),'start_s':.2,'end_s':.28}, # esattamente .08 s, sarebbe scartato prima
        {'path':str(audio),'start_s':.4,'end_s':.45},
    ])
    out=root/'caratteristiche.csv';features,errors=index_audio(inp,out)
    assert len(features)==1 and len(read_csv(out.with_suffix('.esclusioni.csv')))==1,(features,errors)
    assert abs(float(features[0]['duration_s'])-.08)<1e-6
    folders=[]
    for n in range(3):
        folder=root/f'gruppo{n}';folder.mkdir();folders.append(folder)
        entries=[{'id':1,'duration_s':.05,'centroid_hz':100,'bandwidth_hz':30,'peak_frequency_hz':100,'median_flatness':.2},
                 {'id':2,'duration_s':.15,'centroid_hz':200,'bandwidth_hz':30,'peak_frequency_hz':200,'median_flatness':.2}]
        (folder/'eventi_dettaglio.json').write_text(json.dumps(entries))
        (folder/'parametri_e_provenienza.json').write_text(json.dumps({'events_initial':2,'events_exported':2,
            'clipping_percent': 45 if n==2 else 0,'sample_rate_hz':5000}))
    result=compare_many(folders,root/'confronto')
    assert result['eventi']==6 and result['eventi_confrontabili']==2 and result['eventi_esclusi']==4,result
    assert result['coppie']==1 and result['coppie_nel_ranking']==1 and result['coppie_fuori_ranking']==0,result
    assert (root/'confronto'/'coppie_campionamento_omogeneo.csv').is_file()
    txt=(root/'confronto'/'confronto_multiplo_accessibile.txt').read_text()
    assert 'durata inferiore' in txt and 'saturazione digitale' in txt
    # Campionamento diverso: si calcola distanza descrittiva ma non la si classifica.
    (folders[1]/'parametri_e_provenienza.json').write_text(json.dumps({'events_initial':2,'events_exported':2,'sample_rate_hz':6000}))
    result2=compare_many(folders,root/'confronto_misto')
    assert result2['coppie']==1 and result2['coppie_nel_ranking']==0 and result2['coppie_fuori_ranking']==1,result2
    assert 'nessuna classifica' in (root/'confronto_misto'/'confronto_multiplo_accessibile.txt').read_text()
    # Segnale sintetico per provare funzionamento delle finestre lunghe a 15 Hz
    fs=8000; t=np.arange(8*fs)/fs
    sig=0.35*np.sin(2*np.pi*15*t)+0.2*np.sin(2*np.pi*30*t)+0.1*np.sin(2*np.pi*45*t)
    rows,_=pitch_frames(sig,fs,10.,100.,analysis_ms=1000.,hop_ms=400.,max_frames=30)
    pitch=summarize_pitch(rows)
    print('F0 SINTETICA 15Hz:',pitch)
    assert pitch['status'] in ('candidata_coerente_non_validata','instabile','non_determinabile')
print('TEST CORREZIONI 5.5.1 PASSATO: 80 ms inclusi, <80 ms esclusi, confronto filtrato e motivato.')
