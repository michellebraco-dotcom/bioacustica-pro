from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import soundfile as sf
from indici_ecoacustici import calculate
with TemporaryDirectory() as td:
    root=Path(td); fs=12000;t=np.arange(fs*3)/fs
    sf.write(root/'a.wav',.3*np.sin(2*np.pi*200*t),fs)
    report=calculate(root/'a.wav',root/'out',(100,400),(1000,3000),block_s=1)
    assert report.exists()
    import csv
    rows=list(csv.DictReader((root/'out'/'indici_ecoacustici.csv').open()))
    assert len(rows)==3 and all(float(r['ndsi'])<-.95 for r in rows)
    assert all(float(r['aci'])>=0 for r in rows)
    sf.write(root/'silence.wav',np.zeros(fs*2),fs)
    report=calculate(root/'silence.wav',root/'silent',(100,400),(1000,3000),block_s=1)
    assert 'non determinabile' in report.read_text()
    try:calculate(root/'a.wav',root/'invalid',(100,400),(5000,7000))
    except ValueError:pass
    else:raise AssertionError('Nyquist non verificato')
print('4.6: ACI, NDSI, silenzio, Nyquist e rapporto accessibile OK')
