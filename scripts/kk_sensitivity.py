"""Sensitivity of the Booij-Thoone score S_KK to small shift perturbations.

Reproduces the +/- 0.03-decade perturbation analysis quoted in the
manuscript (Results, causality subsection): the raw S_KK score moves by
several units under perturbations far below the accuracy of the leading
methods, so differences inside that range carry no ranking information.

Run:  python scripts/kk_sensitivity.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import logging
logging.disable(logging.INFO)
from new_method import DMADataReader
from new_method.utils import compute_kk_score
from sgw_v3 import GlobalMasterCurveV3

RESULTS = ROOT / 'results'
PERTURB = 0.03      # decades
N_TRIALS = 20
METHODS = {'SGW-TTS': 'SGWTTS', 'MAL': 'MAL', 'CFS': 'CFS'}

reader = DMADataReader()
data = reader.read(str(ROOT / 'new_method' / 'Data'))
temps = np.array(sorted(data.keys()))
helper = GlobalMasterCurveV3()
rng = np.random.default_rng(0)

for name, key in METHODS.items():
    sh = np.load(RESULTS / f'shifts_{key}.npy')
    base = compute_kk_score(helper._assemble_master_curve(data, temps, sh))
    scores = []
    for _ in range(N_TRIALS):
        pert = sh + rng.uniform(-PERTURB, PERTURB, size=sh.shape)
        mc = helper._assemble_master_curve(data, temps, pert)
        scores.append(compute_kk_score(mc))
    scores = np.array(scores)
    print(f'{name:8s}  base={base:6.2f}   perturbed '
          f'min={scores.min():6.2f}  median={np.median(scores):6.2f}  '
          f'max={scores.max():6.2f}')
