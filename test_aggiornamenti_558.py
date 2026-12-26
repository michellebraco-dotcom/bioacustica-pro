"""Controlli menu aggiornamenti: conferma obbligatoria e nessuna rete."""
from unittest.mock import patch
import laboratorio_bioacustica_pro as app

assert any(num=='7' for num,_,_ in app.MENU_SECTIONS)
assert 'AGGIORNAMENTI E MANUTENZIONE' in [label for _,label,_ in app.MENU_SECTIONS]

commands=[]
def fake_call(*args):
    commands.append(args)
    return 0
with patch.object(app,'_updates_call',side_effect=fake_call), patch('builtins.input',side_effect=['','NO']):
    assert app.updates_menu('updates:install')==0
assert commands==[()],commands  # Solo anteprima senza conferma

commands.clear()
with patch.object(app,'_updates_call',side_effect=fake_call), patch('builtins.input',side_effect=['/tmp/Bioacustica_5_5_8.zip','AGGIORNA']):
    try:
        app.updates_menu('updates:install')
    except SystemExit as exc:
        assert exc.code==0
    else:raise AssertionError('Dopo un aggiornamento deve chiudere il vecchio menu')
assert commands==[('--zip','/tmp/Bioacustica_5_5_8.zip'),('--zip','/tmp/Bioacustica_5_5_8.zip','--installa')],commands
commands.clear()
with patch.object(app,'_updates_call',side_effect=fake_call):
    app.updates_menu('updates:search')
assert commands==[('--cerca',)]
print('5.5.8: menu aggiornamenti, conferma, chiusura dopo installazione, ricerca solo locale OK')
