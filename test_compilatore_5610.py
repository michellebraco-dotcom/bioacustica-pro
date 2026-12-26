"""Verifica selezione interprete anche quando il programma è un .app/.exe."""
import sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import gestore_aggiornamenti_557 as up
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'python'; p.touch()
    with patch.object(up.sys,'frozen',True,create=True),patch.dict(up.os.environ,{'BIOACUSTICA_BUILD_PYTHON':str(p)}),patch.object(up.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='BIO_PYTHON='+str(p)+'\n')) as run:
        assert up.compiler_python()==str(p)
        assert run.call_args.args[0][:2]==[str(p),'-c']
    with patch.object(up.sys,'frozen',True,create=True),patch.dict(up.os.environ,{'BIOACUSTICA_BUILD_PYTHON':str(p)}),patch.object(up.subprocess,'run',return_value=SimpleNamespace(returncode=1,stdout='')):
        try:up.compiler_python()
        except RuntimeError:pass
        else:raise AssertionError('Rilevato un falso interprete')
# Sintassi sorgenti realmente consegnate al compilatore.
import ast
root=Path(__file__).parent
for name in ('STRUMENTO_COMPILA_APP.txt','AVVIATORE_APP.txt'):
    ast.parse((root/name).read_text(encoding='utf-8'),filename=name)
assert 'pyarrow' in (root/'STRUMENTO_COMPILA_APP.txt').read_text()
print('Selezione Python da binario congelato e sintassi kit compilatore: OK; build Mac/Windows non effettuata')
