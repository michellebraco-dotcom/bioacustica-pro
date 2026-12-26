"""Regression test: the historic 11-item menu must not be printed for routed actions."""
import contextlib
import io
from unittest.mock import patch
import laboratorio_bioacustica_pro as app

def test_direct_comparison():
    output=io.StringIO()
    with patch('builtins.input',side_effect=['3','0']),patch.object(app,'interactive_comparisons') as compare,contextlib.redirect_stdout(output):
        app.interactive()
    assert compare.call_count==1
    assert '11. Elaborazione audio' not in output.getvalue()
    assert '3. Confronta registrazioni' in output.getvalue()

def test_legacy_route_silent():
    output=io.StringIO()
    with patch.object(app,'interactive_comparisons') as compare,contextlib.redirect_stdout(output):
        app.interactive_legacy('6')
    assert compare.call_count==1
    assert '11. Elaborazione audio' not in output.getvalue()

if __name__=='__main__':
    test_direct_comparison()
    test_legacy_route_silent()
    print('5.3.1: navigazione diretta e menu storico nascosto: OK')
