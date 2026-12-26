#!/usr/bin/env python3
"""Test isolati di portabilita e ripristino; nessuna modifica ai progetti utente."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib, subprocess, sys, csv
import numpy as np
import soundfile as sf
import bioacustica_ml as ml

def main():
    with TemporaryDirectory(prefix='bio42_portable_') as td:
        root=Path(td)
        wav=root/'segnale.wav'
        sf.write(wav,np.zeros(16000),16000)
        digest=hashlib.sha256(wav.read_bytes()).hexdigest()
        index=root/'indice.csv'
        ml.write_csv(index,['path','source_sha256'],[{'path':str(wav),'source_sha256':digest}])
        target=root/'nuovo_computer';target.mkdir()
        copied=target/wav.name
        copied.write_bytes(wav.read_bytes())
        wav.rename(root/'segnale.wav.spostato')
        output=root/'recuperato.csv'
        assert ml.relink_index(index,target,output)==1
        assert Path(ml.read_csv(output)[0]['path']).resolve()==copied.resolve()
        # Mac /var vs /private/var are equivalent after resolve().
        installer=Path(__file__).parent/'prepara_versione_55_sicura.py'
        p=subprocess.run([sys.executable,str(installer),'--help'],capture_output=True,text=True)
        assert p.returncode==0,p.stderr
    print('PORTABILITA 5.5.1: recupero SHA-256 e interfaccia installatore sicuro OK')
if __name__=='__main__':main()
