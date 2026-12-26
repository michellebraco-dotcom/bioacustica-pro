"""Test multipiattaforma e menu aggiornamenti, senza accesso rete."""
import os, sys, tempfile, shutil, zipfile, json, hashlib
from pathlib import Path
from unittest.mock import patch
import gestore_aggiornamenti_557 as up
import laboratorio_bioacustica_pro as app

package_source=Path(__file__).parent

def tiny_zip(path, vers):
    # Esempio minimo valido per verifica dei pacchetti ZIP.
    root=f'Bioacustica_{vers.replace(".", "_")}'
    payload={
      'laboratorio_bioacustica_pro.py':b'print("demo")\n',
      'MANIFEST.json':b'{}',
      'gestore_aggiornamenti_557.py':b'print("manager")\n'
    }
    hashes={name:hashlib.sha256(value).hexdigest() for name,value in payload.items()}
    payload['IMPRONTE_SHA256.json']=json.dumps(hashes).encode()
    with zipfile.ZipFile(path,'w') as z:
        for name,data in payload.items():z.writestr(root+'/'+name,data)

with tempfile.TemporaryDirectory() as td:
    home=Path(td)/'Utente'
    d=home/'Downloads';d.mkdir(parents=True)
    c=Path(td)/'Extra' ;c.mkdir()
    tiny_zip(d/'qualunque_nome.zip','5.5.9')
    tiny_zip(c/'bioagg.zip','5.6.0')
    with patch.object(up.Path,'home',return_value=home),patch.dict(os.environ,{'BIOACUSTICA_UPDATE_DIRS':str(c)}):
        found=up.valid_packages()
        assert len(found)==2,found
        assert up.choose_zip()==c/'bioagg.zip'
    with patch.object(up.Path,'home',return_value=home),patch.dict(os.environ,{'BIOACUSTICA_UPDATE_DIRS':''}):
        assert up.choose_zip()==d/'qualunque_nome.zip'
        assert up.choose_zip([c])==c/'bioagg.zip'
    cloud=home/'Library/Mobile Documents/com~apple~CloudDocs/Downloads';cloud.mkdir(parents=True)
    with patch.object(up.Path,'home',return_value=home),patch.object(up.sys,'platform','darwin'):
        folders=up.download_folders()
        assert d in folders and cloud in folders,folders
    from types import SimpleNamespace
    import contextlib
    class FakeKey:
        def __enter__(self):return self
        def __exit__(self,*a):return False
    fake=SimpleNamespace(HKEY_CURRENT_USER=object(),OpenKey=lambda *_: FakeKey(),QueryValueEx=lambda *_: (str(c),1))
    with patch.object(up.Path,'home',return_value=home),patch.object(up.sys,'platform','win32'),patch.dict(sys.modules,{'winreg':fake}):
        folders=up.download_folders()
        assert d in folders and c in folders,folders
    local=home/'.config'; local.mkdir()
    (local/'user-dirs.dirs').write_text('XDG_DOWNLOAD_DIR="$HOME/Downloads"\n')
    with patch.object(up.Path,'home',return_value=home),patch.object(up.sys,'platform','linux'):
        assert d in up.download_folders()
assert any(a=='updates:folder' for _,_,entries in app.MENU_SECTIONS for _,a in entries)
with patch.object(app,'_updates_call',return_value=0) as call,patch('builtins.input',return_value=str(c)):
    assert app.updates_menu('updates:folder')==1  # temp dir rimosso, nessuna chiamata
    call.assert_not_called()
print('PORTABILITA AGGIORNAMENTI 5.5.9 OK')
