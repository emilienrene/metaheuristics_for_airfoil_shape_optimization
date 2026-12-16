"""Run two 250-update DAE11 PARSEC-CMAES cases with parameter tracking.

Uses the existing DAE11 one-point study wrapper, not a new optimizer loop.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surfaces', type=Path, help='Factor-5 surface folder; latest by default')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--generations', type=int, default=250)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default=os.environ.get('RAIFOIL_BACKEND', 'cpu'))
    parser.add_argument('--constrained-pool', type=int, default=20000)
    args = parser.parse_args()
    if args.generations < 1 or args.constrained_pool <= 100:
        parser.error('Positive generations and candidate pool >100 required')
    if args.surfaces:
        surface = args.surfaces.resolve()
    else:
        candidates = []
        for p in (ROOT / 'studies').glob('parsec_surfaces_*'):
            if (p / 'surface_settings.json').is_file():
                meta = json.loads((p / 'surface_settings.json').read_text())
                if meta.get('bounds_scale') == 5:
                    candidates.append(p)
        if not candidates:
            raise RuntimeError('No factor-5 surfaces found; pass --surfaces')
        surface = max(candidates, key=lambda p: p.stat().st_mtime)
    meta = json.loads((surface / 'surface_settings.json').read_text())
    if meta.get('bounds_scale') != 5:
        raise ValueError('This trial requires a factor-5 surface snapshot')
    bounds = pd.read_csv(surface / 'bounds.csv')
    settings = meta['operating_settings']
    tag = 'parsec_trajectory_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = ROOT / 'studies' / tag
    output.mkdir(exist_ok=False)
    bounds.to_csv(output / 'bounds.csv', index=False)
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(('CASE_', 'MATRIX_', 'GEN0_', 'PARSEC_', 'DRELA_DAE11_',
                         'CL_TARGET_', 'CM_SELECTION_', 'GEOM_INTERSECTION_')):
            env.pop(k)
    env.update(settings.get('environment', {}))
    env.update({
        'RAIFOIL_BACKEND': args.backend, 'STUDY_SEED': str(args.seed),
        'PARSEC_STUDY_BOUNDS_FILE': str(output / 'bounds.csv'),
        'CASE_RESULTS_ROOT': str(output), 'CASE_ALLOW_EXISTING_RESULTS': '1',
        'CASE_MATRIX_CASES': 'parsec:cmaes', 'CASE_NUM_GEN': str(args.generations),
        'CASE_POP_SIZE': '100', 'OPTIMIZER_PLOT': '0', 'GEN0_MIN_FEASIBLE_FRACTION': '0',
        'DRELA_DAE11_ACTIVE_CONSTRAINTS': 'te_angle,t90,t33,cm',
        'DRELA_DAE11_CONSTRAINT_MODE': 'deb', 'DRELA_DAE11_FEASIBILITY_TOL': '1',
        'DRELA_DAE11_CM_TARGET': '.053639', 'DRELA_DAE11_CM_SCALE': '.02',
        'DRELA_DAE11_T33_TARGET': '.128', 'DRELA_DAE11_T33_SCALE': '.001',
        'DRELA_DAE11_T90_TARGET': '.014', 'DRELA_DAE11_T90_SCALE': '.001',
        'DRELA_DAE11_TE_ANGLE_TARGET': '6.25', 'DRELA_DAE11_TE_ANGLE_SCALE': '2.5',
        'INVERSE_SELECTED_METHODS': settings['inverse'],
    })
    for key, value in [('CASE_AOA_MIN', 'aoa_min'), ('CASE_AOA_MAX', 'aoa_max'),
                       ('CASE_AOA_N_POINTS', 'aoa_n_points'), ('CASE_MACH', 'mach'),
                       ('CASE_RE', 'reynolds'), ('CASE_CL_TARGET', 'cl_target')]:
        env[key] = str(settings[value])
    (output / 'trajectory_settings.json').write_text(json.dumps({
        'surfaces': str(surface), 'seed': args.seed, 'generations': args.generations,
        'constrained_pool': args.constrained_pool, 'unconstrained_pool': 0,
        'population_size': 100, 'bounds': 'factor5 for both initialization and subsequent search',
        'history': 'All evaluated members, generation0 after initialization; no pool history',
        'unconstrained_operating_point': 'Exact CL, per existing one-point study script',
        'constrained_operating_point': 'CL +/-0.02, closest CM target',
    }, indent=2) + '\n')
    for case in ('constrained', 'unconstrained'):
        case_env = dict(env, CASE_STUDY_CASES=case, PARAMETER_HISTORY_CASE=case,
                        PARAMETER_HISTORY_FILE=str(output / case / 'history.csv'),
                        GEN0_CANDIDATE_POOL_SIZE=str(args.constrained_pool if case == 'constrained' else 0),
                        CL_TARGET_TOLERANCE='.02', CM_SELECTION_TARGET='.053639',
                        CM_SELECTION_TOLERANCE='.02')
        print(f'Running {case}: {output}', flush=True)
        subprocess.run(['bash', 'studies/run_drela_dae11_one_point.sh'],
                       cwd=ROOT, env=case_env, check=True)
        tables = [pd.read_csv(p) for p in (output / 'constrained/history.csv',
                  output / 'unconstrained/history.csv') if p.is_file()]
        pd.concat(tables, ignore_index=True, sort=False).to_csv(output / 'history.csv', index=False)
    print(f'History: {output / "history.csv"}')


if __name__ == '__main__':
    main()
