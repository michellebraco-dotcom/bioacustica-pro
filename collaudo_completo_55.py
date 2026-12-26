#!/usr/bin/env python3
"""Collaudo riproducibile, isolato, senza installazione. Report JSON e TXT."""
import shutil, site
import argparse, ast, importlib.util, json, os, pathlib, subprocess, sys, tempfile, time
ROOT=pathlib.Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,default=ROOT/'rapporti_collaudo');p.add_argument('--timeout',type=int,default=100);a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True)
 pyfiles=sorted(ROOT.glob('*.py'));syntax=[]
 for f in pyfiles:
  try: ast.parse(f.read_text(encoding='utf-8'));syntax.append({'file':f.name,'ok':True})
  except Exception as e: syntax.append({'file':f.name,'ok':False,'error':str(e)})
 deps={name:importlib.util.find_spec(name) is not None for name in ('numpy','scipy','soundfile','sklearn','pywt','docx')}
 tests=sorted(ROOT.glob('test_*.py'));results=[]
 with tempfile.TemporaryDirectory(prefix='bio55_collaudo_') as temp:
  for f in tests:
   sandbox=pathlib.Path(temp)/f.stem; sandbox.mkdir()
   source=sandbox/'sorgente';source.mkdir()
   for original in ROOT.iterdir():
    if original.is_file():shutil.copy2(original,source/original.name)
   home=sandbox/'home';home.mkdir()
   env=os.environ.copy();env.update(HOME=str(home),USERPROFILE=str(home),BIOACUSTICA_HOME=str(home/'Documents/Bioacustica'),PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
   user_site=site.getusersitepackages()
   if isinstance(user_site,str) and pathlib.Path(user_site).is_dir():env['PYTHONPATH']=os.pathsep.join([user_site,env.get('PYTHONPATH','')]).rstrip(os.pathsep)
   start=time.monotonic()
   try:
    r=subprocess.run([sys.executable,str(source/f.name)],cwd=source,env=env,text=True,capture_output=True,timeout=a.timeout)
    item={'test':f.name,'status':'PASS' if r.returncode==0 else 'FAIL','exit_code':r.returncode,'seconds':round(time.monotonic()-start,2),'stdout_tail':r.stdout[-1800:],'stderr_tail':r.stderr[-1800:]}
   except subprocess.TimeoutExpired as e: item={'test':f.name,'status':'TIMEOUT','seconds':round(time.monotonic()-start,2),'error':str(e)}
   results.append(item);print(item['status'],f.name,flush=True)
 report={'python':sys.version,'syntax':syntax,'dependencies':deps,'tests':results,'warning':'PASS significa solo che lo script termina con codice 0; cercare SKIP nei log. Non certifica accuratezza biologica o accessibilita con screen reader.'}
 (a.out/'collaudo_55.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 lines=['COLLAUDO BIOACUSTICA 5.6.10','Python: '+sys.version.split()[0],f'File Python: {len(syntax)}; sintassi OK: {sum(x["ok"] for x in syntax)}','Dipendenze: '+', '.join(f'{k}={"OK" if v else "ASSENTE"}' for k,v in deps.items()),f'Test: {len(results)}; PASS: {sum(x["status"]=="PASS" for x in results)}; FAIL/TIMEOUT: {sum(x["status"]!="PASS" for x in results)}','']
 lines.extend(f'{x["status"]}: {x["test"]} ({x["seconds"]}s)' for x in results)
 lines+=['','ATTENZIONE: i test possono contenere skip; consultare JSON. Non certifica VoiceOver/NVDA, validazione biologica, separazione di animali o installazione Mac/Windows.']
 (a.out/'collaudo_55.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('\n'.join(lines));return 0 if all(x['ok'] for x in syntax) and all(x['status']=='PASS' for x in results) else 1
if __name__=='__main__':sys.exit(main())
