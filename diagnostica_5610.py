"""Diagnostica locale testuale senza installazioni o modifiche ai progetti."""
import argparse, importlib, importlib.metadata, json, platform, subprocess, sys
from pathlib import Path

def diagnosi():
    spec={'numpy':'numpy','scipy':'scipy','soundfile':'soundfile','sklearn':'scikit-learn',
          'pywt':'PyWavelets','pyarrow':'pyarrow','datasets':'datasets','huggingface_hub':'huggingface_hub'}
    moduli={}
    for mod,dist in spec.items():
        try:
            importlib.import_module(mod)
            moduli[dist]={'stato':'disponibile','versione':importlib.metadata.version(dist)}
        except Exception as e: moduli[dist]={'stato':'non_disponibile','errore':str(e)}
    try:
        if getattr(sys,'frozen',False): raise OSError('App compilata: pip check richiede l’interprete Python esterno, non il binario autonomo')
        p=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True,timeout=60)
        check={'codice':p.returncode,'risultato':(p.stdout+p.stderr).strip()}
    except (OSError,subprocess.TimeoutExpired) as e: check={'stato':'non_eseguito','errore':str(e)}
    core=all(moduli[k]['stato']=='disponibile' for k in ('numpy','scipy','soundfile','scikit-learn','PyWavelets'))
    return dict(piattaforma=platform.platform(),python=platform.python_version(),interprete=sys.executable,
        moduli=moduli,moduli_base_disponibili=core,pip_check=check,
        nota='pip check verifica compatibilità dichiarate, non vulnerabilità. Dataset e accessibilità fisica non verificati.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rapporto');a=p.parse_args()
    result=diagnosi()
    text=json.dumps(result,ensure_ascii=False,indent=2)
    print(text)
    if a.rapporto:
        from scientifico_564 import atomic_text
        atomic_text(a.rapporto,text+'\n')
if __name__=='__main__':main()
