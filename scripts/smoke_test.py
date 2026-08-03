"""~30-second smoke test: SGW-TTS end-to-end on the real data."""
import sys, time, logging
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.disable(logging.INFO)

import numpy as np
from new_method import DMADataReader
from sgw_v3 import GlobalMasterCurveV3

data = DMADataReader().read(str(ROOT / 'new_method' / 'Data'))
t0 = time.time()
m = GlobalMasterCurveV3()
r = m.build(data, T_ref=55.0)
sh = r.log_shift_factors
print(f"shifts: span {sh.max()-sh.min():.2f} decades "
      f"[{sh.min():.2f}, {sh.max():.2f}]")
s = m.spectrum_
print(f"spectrum: {s['n_modes']} modes, E0={s['E0']:.0f} MPa, "
      f"Einf={s['E_inf']:.1f} MPa")
print(f"log-R2 storage/loss: "
      f"{m.spec_info_['r2_log_storage_model']:.4f}/"
      f"{m.spec_info_['r2_log_loss_model']:.4f}")
print(f"runtime: {time.time()-t0:.1f} s")
assert 20 < sh.max() - sh.min() < 25
assert m.spec_info_['r2_log_storage_model'] > 0.99
print("SMOKE TEST PASSED")
