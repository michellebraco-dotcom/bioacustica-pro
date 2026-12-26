#!/usr/bin/env python3
"""Verifiche offline percorsi persistenti, safety, ripresa e downloader campioni."""
import os, tempfile, io, csv, json, sys, subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
import dataset_scientifico_555 as mod
import scarica_campioni as samples

with tempfile.TemporaryDirectory(prefix='bio_paths_5551_') as td:
    temp=Path(td)
    os.environ['BIOACUSTICA_DATASET_ROOT']=str(temp/'Dataset_Scientifici')
    os.environ['BIOACUSTICA_HOME']=str(temp/'Root_Progetti')
    p1=temp/'cwd_one'; p2=temp/'cwd_two'; p1.mkdir();p2.mkdir()
    cwd=Path.cwd()
    sample_dir=mod.storage_root()
    assert mod.storage_path('Dataset_Watkins_555')==sample_dir/'Dataset_Watkins_555'
    assert mod.storage_path('Indice_Watkins_555','index')==sample_dir/'Indici'/'Indice_Watkins_555'
    assert mod.storage_path('Modello_Watkins_555','model')==sample_dir/'Modelli'/'Modello_Watkins_555'
    assert mod.storage_path(str(temp/'custom'))==temp/'custom'
    try:
        mod.storage_path('../fuga')
        raise AssertionError('Path traversal relative accepted')
    except ValueError: pass
    assert samples.audio_destination('Registrazioni_test')==temp/'Root_Progetti'/'Registrazioni'/'Registrazioni_test'
    assert samples.audio_destination(str(temp/'personalizzati'))==temp/'personalizzati'
    try:
        samples.audio_destination('../fuori')
        raise AssertionError('Path traversal samples accepted')
    except ValueError: pass
    sr=4000; tm=np.arange(sr)/sr
    fh=io.BytesIO();sf.write(fh,.3*np.sin(2*np.pi*123*tm),sr,format='WAV',subtype='PCM_24')
    raw=fh.getvalue()
    rows=[]
    for i in range(4):
        rows.append(dict(audio={'bytes':raw if i==0 else raw.replace(b'IT', b'IT')},
                         scientific_name='SpeciesA' if i%2==0 else 'SpeciesB',
                         record_number=f'120200{i}',observation_date=f'2020-02-0{i+1}',
                         location={'name':['Place']},note='offline'))
    os.chdir(p1)
    try:
        first=mod.collect('Dataset_Watkins_555',rows_provider=rows,pinned_revision='a'*40,
                          batch=2,per_species=2,max_total=4,max_scanned=4,max_mb=10)
        os.chdir(p2)
        second=mod.collect('Dataset_Watkins_555',rows_provider=rows,pinned_revision='a'*40,
                           batch=2,per_species=2,max_total=4,max_scanned=4,max_mb=10)
        assert first['files']==2 and second['files']==4,(first,second)
        assert first['cartella_dataset']==second['cartella_dataset']
        assert Path(first['cartella_dataset'])==sample_dir/'Dataset_Watkins_555'
        assert not list(p1.rglob('*.wav')) and not list(p2.rglob('*.wav'))
        assert mod.verify('Dataset_Watkins_555')['verificati']==4
        dataset=Path(second['cartella_dataset'])
        catalog=dataset/'catalogo_provenienza.csv'
        before=catalog.read_bytes()
        with catalog.open(newline='',encoding='utf-8') as fd: rows_csv=list(csv.DictReader(fd)); fields=fd.readline()
        rows_csv[0]['path']='../fuori.wav'
        with catalog.open('w',newline='',encoding='utf-8') as fd:
            w=csv.DictWriter(fd,fieldnames=list(rows_csv[0]));w.writeheader();w.writerows(rows_csv)
        try:
            mod.collect('Dataset_Watkins_555',rows_provider=rows,pinned_revision='a'*40,
                        batch=2,per_species=2,max_total=4,max_scanned=4,max_mb=10)
            raise AssertionError('Unsafe catalog accepted')
        except ValueError as exc: assert 'Percorso non sicuro' in str(exc),str(exc)
        catalog.write_bytes(before)
        # non sovrascrivere WAV validi, né salvarli nella cartella codice.
        f=dataset/rows_csv[1]['path']; before_wav=f.read_bytes()
        assert mod.verify('Dataset_Watkins_555')['verificati']==4
        assert f.read_bytes()==before_wav
        # Campioni: download offline da file locale, destinazione fuori dal codice
        source=temp/'from_source.wav';source.write_bytes(raw)
        item={'format':'wav','id':'campione_locale','url':source.as_uri()}
        target=samples.audio_destination('Registrazioni_test');target.mkdir(parents=True)
        dest, status=samples.fetch(item,target,3)
        assert status=='scaricato' and dest.parent==temp/'Root_Progetti'/'Registrazioni'/'Registrazioni_test'
        dest2,status2=samples.fetch(item,target,3)
        assert status2=='gia presente' and dest2.read_bytes()==raw
    finally: os.chdir(cwd)
print('TEST 5.5.5.1: percorsi stabili tra cwd, personalizzazione, sicurezza, resume, cataloghi, WAV e campioni OK')
