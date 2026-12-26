#!/usr/bin/env python3
"""Test riproducibili, NON validazione biologica: campioni sintetici + balena reale."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv, json, os, sys, shutil
import numpy as np
import soundfile as sf
import bioacustica_ml as ml


def main():
    ml.self_test()
    with TemporaryDirectory(prefix='bioacustica_ml_') as td:
        root=Path(td)
        fs=16000; rng=np.random.default_rng(9001)
        entries=[]
        # 4 registrazioni indipendenti per classe, 3 eventi dello stesso file.
        for cls in ('tono', 'rumore'):
            for run in range(4):
                x=np.zeros(3*fs)
                for k in range(3):
                    n=fs;t=np.arange(n)/fs
                    if cls=='tono':
                        f=300+run*4+k*2
                        sig=.16*np.sin(2*np.pi*f*t)+.04*np.sin(2*np.pi*2*f*t)
                        sig+=.005*rng.normal(size=n)
                    else:
                        sig=.10*rng.normal(size=n)
                    x[k*fs:(k+1)*fs]=sig
                wav=root/f'{cls}_{run}.wav';sf.write(wav,x,fs)
                for k in range(3):
                    entries.append(dict(path=str(wav),group=f'{cls}_{run}',label=cls,start_s=k,end_s=k+1))
        source=root/'annotazioni.csv'
        ml.write_csv(source,list(entries[0]),entries)
        feats=root/'features.csv'
        rows,issues=ml.index_audio(source,feats)
        assert len(rows)==24 and not issues,(len(rows),issues)
        assert len(set(r['group'] for r in rows))==8
        result=ml.train_classifier(feats,root/'Model')
        assert len(result['classes'])==2
        cv=json.loads((root/'Model/validazione_ml.json').read_text())
        assert cv['grouped_folds']==3 and cv['balanced_accuracy']>.85,cv
        pred=ml.predict_classifier(root/'Model/modello_classificatore.json',feats,root/'pred.csv')
        assert len(pred)==24
        flagged=ml.active_learning(root/'pred.csv',root/'da_rivedere.csv',limit=5)
        assert len(flagged)==5
        flagged[0]['etichetta_umana']='tono'
        ml.write_csv(root/'da_rivedere.csv',list(flagged[0]),flagged)
        assert ml.apply_manual_labels(feats,root/'da_rivedere.csv',root/'nuovo_dataset.csv')==1
        groups=ml.clustering(feats,root/'Cluster')
        assert len(groups)==24
        nn=ml.nearest(feats,rows[0]['id'],root/'simili.csv',5)
        assert len(nn)==5
        cmp=ml.compare_recordings(feats,root/'confronto.csv')
        assert len(cmp)==28
        seq=ml.sequences(feats,root/'Seq')
        assert len(seq)==24
        ml.sonify_feature_sequence(feats,root/'sonif.wav')
        assert sf.info(root/'sonif.wav').frames>0
        ml.soundscape(root/'tono_0.wav',root/'Scape',window_s=1.)
        # Localizzazione multi-idrofono: ritardo noto e plausibile.
        impulse=np.zeros(8192);impulse[1200:1210]=np.hanning(10)
        second=np.zeros_like(impulse);second[1203:1213]=np.hanning(10)
        multi=root/'stereo.wav';sf.write(multi,np.column_stack((impulse,second)),fs)
        loc=ml.localize_two_channels(multi,.30,1500.,root/'TDOA',duration_s=.5)
        assert abs(loc['ritardo_campioni'])<=4,loc
        # Classi su singole registrazioni: VALIDAZIONE DEVE RIFIUTARE.
        disjoint=[dict(r) for r in rows if r['group'] in {'tono_0','rumore_0'}]
        ml.write_csv(root/'insufficient.csv',list(disjoint[0]),disjoint)
        try:ml.train_classifier(root/'insufficient.csv',root/'Insufficient')
        except ValueError as exc:assert '2 registrazioni' in str(exc)
        else:raise AssertionError('Errore grave: ha validato su una sola registrazione per classe')
        # controllo high-frequency: banda non osservabile con Nyquist < 20k
        assert all(r['high_freq_6000_20000'] is None for r in rows)
        # Frequenza 30kHz: misurabile solo con campionamento oltre 60kHz.
        fs_hi=250000;th=np.arange(fs_hi//2)/fs_hi
        ultra=.2*np.sin(2*np.pi*30000*th)
        hif=ml._features(ultra,fs_hi)
        assert 29000<hif['peak_frequency_hz']<31000,hif['peak_frequency_hz']
        assert hif['high_freq_20000_80000'] is not None
        # Ripristino progetto dopo spostamento del file; verifica hash del contenuto.
        portable=root/'portabile.csv'
        one=rows[:1]
        ml.write_csv(portable,list(one[0]),one)
        original=Path(one[0]['path'])
        remote=root/'AltroComputer';remote.mkdir()
        shutil.copy2(original,remote/original.name)
        os.rename(original,original.with_name(original.name+'.spostato'))
        recovered=root/'recuperato.csv'
        assert ml.relink_index(portable,remote,recovered)==1
        assert Path(ml.read_csv(recovered)[0]['path']).resolve()==(remote/original.name).resolve()
        os.rename(original.with_name(original.name+'.spostato'),original)
        print('ML COMPLETO: 24 eventi / 8 registrazioni indipendenti, grouped CV, cluster, search, modello safe-JSON, active learning, sequenze, sonificazione, soundscape, TDOA, rifiuto dati insufficienti.')
        print('Balanced accuracy CV su soli sintetici:',cv['balanced_accuracy'])
    # audio reale: nessuna etichetta biologica, solo misure.
    wav=Path(__file__).parent/'balena_campione_test.wav'
    assert wav.exists()
    with TemporaryDirectory(prefix='bioacustica_reale_') as td:
        rows,issues=ml.index_audio(wav,Path(td)/'balena_caratteristiche.csv')
        assert rows and not issues
        assert all(r['label']=='' for r in rows)
        print('BALENA REALE: finestre indicizzate',len(rows),'senza inventare specie o classi.')
    print('TUTTI I TEST ML PASSATI. Non dimostrano accuratezza biologica su dati di campo.')


if __name__=='__main__':main()
