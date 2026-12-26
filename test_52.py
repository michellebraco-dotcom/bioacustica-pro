import tempfile
from pathlib import Path
import numpy as np
from esploratore_spettrogramma import discover_matrices, interactive
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for label in ('A', 'B'):
        folder=root/label;folder.mkdir()
        np.savez_compressed(folder/'matrice_spettrogramma.npz', freq_hz=np.array([100.,200.]),time_s=np.array([0.,1.]),psd_fs2_per_hz=np.ones((2,2)))
    assert len(discover_matrices([root])) == 2
    outputs=[]
    cmds=iter(['2','v 100','q'])
    interactive(input_fn=lambda _:next(cmds),output=outputs.append,roots=[root])
    assert any('Trovate 2' in x for x in outputs)
    assert any('PSD' in x for x in outputs)
print('5.2 RICERCA AUTOMATICA MATRICE: TEST SUPERATO')
