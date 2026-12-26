from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np,soundfile as sf
from strumenti_avanzati import process,quality
from indici_ecoacustici import calculate
with TemporaryDirectory() as td:
 p=Path(td);fs=8000;t=np.arange(16000)/fs
 sf.write(p/'original.wav',.2*np.sin(2*np.pi*400*t)+.04*np.sin(2*np.pi*1200*t),fs)
 for kind,kw in [('none',{}),('lowpass',{'low':700}),('highpass',{'low':700}),('bandpass',{'low':300,'high':800}),('notch',{'low':400})]:
  process(p/'original.wav',p/(kind+'.wav'),kind,**kw)
  assert sf.info(p/(kind+'.wav')).frames==16000
 assert len(quality(p/'original.wav',p/'quality'))==1
 calculate(p/'original.wav',p/'eco',(100,300),(300,2000),block_s=1)
 assert 'adi' in (p/'eco'/'indici_ecoacustici.csv').read_text()
 print('4.7: filtri streaming, qualità, ACI NDSI ADI AEI BI OK')
