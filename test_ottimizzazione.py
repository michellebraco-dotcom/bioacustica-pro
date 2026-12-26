#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test 4.1: integrità, percorsi, scritture atomiche e prestazioni.
I benchmark sono illustrativi e non misurano la validità biologica.
"""
from __future__ import annotations
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import time

import numpy as np
import soundfile as sf

import laboratorio_bioacustica_pro as lab
import bioacustica_ml as ml
import bioacustica_ricerca as res


def original_event_detector(x, fs, offset_s=0., threshold_db=8., min_duration_s=.04, hop_s=.01):
    hop=max(1,round(fs*hop_s));win=max(16,round(fs*.025))
    if len(x)<win:return []
    starts=np.arange(0,len(x)-win+1,hop)
    energy=np.array([np.mean(x[k:k+win]**2) for k in starts])
    edb=10*np.log10(np.maximum(energy,1e-16))
    baseline=float(np.percentile(edb,20))
    active=edb>baseline+threshold_db
    chunks=[];begin=None
    for i in range(len(active)+1):
        on=i<len(active) and bool(active[i])
        if on and begin is None:begin=i
        if not on and begin is not None:
            a=float(starts[begin]/fs+offset_s)
            b=float((starts[i-1]+win)/fs+offset_s)
            if b-a>=min_duration_s:chunks.append(dict(start_s=a,end_s=b,peak_db_over_reference=float(np.max(edb[begin:i])-baseline)))
            begin=None
    return chunks


def test_event_equivalence():
    rng=np.random.default_rng(20261031)
    fs=12000
    for seconds in (1., 8., 30.):
        x=rng.normal(0,.006,round(fs*seconds))
        for a,b,freq in ((.3,.6,260), (2.1,2.6,440), (11.,11.3,95)):
            if b<seconds:
                ia=int(a*fs);ib=int(b*fs)
                x[ia:ib]+=.13*np.sin(2*np.pi*freq*np.arange(ib-ia)/fs)
        expected=original_event_detector(x,fs)
        observed=res._energy_events(x,fs)
        assert len(expected)==len(observed),(len(expected),len(observed))
        for old,new in zip(expected,observed):
            assert abs(old['start_s']-new['start_s'])<1e-10
            assert abs(old['end_s']-new['end_s'])<1e-10
            assert abs(old['peak_db_over_reference']-new['peak_db_over_reference'])<1e-6
    return True


def test_atomic_writes(tmp):
    saved=tmp/'saved.csv'
    saved.write_text('previous,content\n1,2\n',encoding='utf-8')
    before=saved.read_bytes()
    def bad_rows():
        yield [1,2]
        raise RuntimeError('Simulated write failure')
    try:
        lab.write_csv(saved,['a','b'],bad_rows())
        raise AssertionError('Failure should propagate')
    except RuntimeError:pass
    assert saved.read_bytes()==before
    assert not list(tmp.glob('.bioacustica_*.tmp'))
    ml.write_csv(saved,['a'],[{'a':'ok'}])
    assert list(csv.DictReader(saved.open(encoding='utf8')))==[{'a':'ok'}]
    ml.write_json(tmp/'safe.json',{'val':1})
    assert json.loads((tmp/'safe.json').read_text())=={'val':1}
    res._csv(tmp/'research.csv',['value'],[{'value':'test'}])
    assert list(csv.DictReader((tmp/'research.csv').open()))==[{'value':'test'}]


def test_scans(tmp):
    root=tmp/'Bioacustica'; (root/'Risultati'/'Bioacustica_Pro'/'Project1').mkdir(parents=True)
    audio=root/'Registrazioni';audio.mkdir()
    other=tmp/'other';other.mkdir()
    report=root/'Risultati'/'Bioacustica_Pro'/'Project1'/'rapporto_accessibile.txt'
    report.write_text('Rapporto test',encoding='utf8')
    npz=root/'Risultati'/'matrice_spettrogramma.npz';npz.write_bytes(b'dummy')
    orig=lab.known_roots
    try:
        lab.known_roots=lambda:iter([root,root/'Risultati',root/'Risultati'/'Bioacustica_Pro',audio,other])
        files=lab.list_project_files('projects')
        assert set(files)=={report,npz},files
    finally:
        lab.known_roots=orig


def test_stream_resume(tmp):
    fs=12000
    seconds=3
    x=np.zeros(fs*seconds,dtype=float)
    t=np.arange(int(.3*fs))/fs
    x[int(.7*fs):int(1.*fs)]=.4*np.sin(2*np.pi*300*t)
    x[int(1.9*fs):int(2.2*fs)]=.3*np.sin(2*np.pi*400*t)
    wav=tmp/'stream.wav';sf.write(wav,x,fs)
    out=tmp/'stream'
    part=res.stream_detect(wav,out,block_s=1.,overlap_s=.2,max_blocks=1)
    assert not part['complete']
    final=res.stream_detect(wav,out,block_s=1.,overlap_s=.2)
    assert final['complete']
    assert final['total_blocks']==3
    again=res.stream_detect(wav,out,block_s=1.,overlap_s=.2)
    assert again['events']==final['events']
    missing=tmp/'should_not_exist'
    try:
        res.stream_detect(wav,missing,block_s=-1.)
        raise AssertionError('Expected invalid block error')
    except ValueError: pass
    assert not missing.exists()


def test_clean_terminal_exit(tmp):
    env=os.environ.copy()
    (tmp/'home').mkdir(exist_ok=True)
    env['BIOACUSTICA_HOME']=str(tmp/'home')
    program=Path(lab.__file__).resolve()
    proc=subprocess.run([sys.executable,str(program)],input='',text=True,
                        capture_output=True,env=env,timeout=20)
    assert proc.returncode==0,(proc.returncode,proc.stderr)
    assert 'Laboratorio chiuso su richiesta' in proc.stdout
    assert 'Traceback' not in proc.stderr


def test_benchmark():
    rng=np.random.default_rng(13241)
    fs=12000
    x=.012*rng.standard_normal(fs*45)
    a=time.perf_counter()
    baseline=original_event_detector(x,fs)
    baseline_s=time.perf_counter()-a
    a=time.perf_counter()
    optimized=res._energy_events(x,fs)
    optimized_s=time.perf_counter()-a
    assert len(baseline)==len(optimized)
    return baseline_s,optimized_s


def main():
    with tempfile.TemporaryDirectory(prefix='bioacustica_4_1_test_') as td:
        tmp=Path(td)
        test_event_equivalence()
        test_atomic_writes(tmp)
        test_scans(tmp)
        test_stream_resume(tmp)
        test_clean_terminal_exit(tmp)
        before,after=test_benchmark()
    print('4.1 TEST SUPERATI: risultati equivalenti, salvataggio atomico, progetti senza duplicati,')
    print('ripresa streaming, parametri invalidi e uscita terminale leggibile.')
    print(f'Energia su 45 s / 12 kHz, riferimento: {before:.4f}s; ottimizzato: {after:.4f}s.')
    print('Benchmark illustrativo, dipendente dalla macchina; non validazione bioacustica.')

if __name__=='__main__':main()
