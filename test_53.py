from pathlib import Path
import tempfile
from confronto_audio_accessibile import audio_files,choose_many
from unittest.mock import patch
with tempfile.TemporaryDirectory() as d:
    root=Path(d);(root/'a.wav').write_bytes(b'abc');(root/'b.FLAC').write_bytes(b'abc');(root/'no.txt').write_bytes(b'abc')
    assert len(audio_files([root,root]))==2
    with patch('builtins.input',return_value='1,2,1'):
        assert len(choose_many(audio_files([root]),'TEST'))==2
    with patch('builtins.input',return_value='1'):
        try:choose_many(audio_files([root]),'TEST')
        except ValueError:pass
        else:raise AssertionError('Doveva rifiutare selezione singola')
print('5.3: ricerca, deduplicazione, selezione multipla OK')
