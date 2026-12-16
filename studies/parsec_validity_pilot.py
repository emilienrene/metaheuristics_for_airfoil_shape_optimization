"""Standalone DAE11 PARSEC validity pilot; no changes to optimizer files.

Run from the repository root:
    RAIFOIL_BACKEND=gpu python3 studies/parsec_validity_pilot.py
Requires the repository's parameterizations and core modules, numpy, pandas, scipy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=20261127)
    parser.add_argument('--backend', choices=['cpu', 'gpu'],
                        default=os.environ.get('RAIFOIL_BACKEND', 'cpu'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--inverse', type=Path, default=Path(os.environ.get(
        'INVERSE_SELECTED_METHODS', str(ROOT / 'dae11_inverse/selected_methods.csv'))))
    parser.add_argument('--geometry-only', action='store_true')
    parser.add_argument('--cl-tolerance', type=float, default=0.0)
    parser.add_argument('--cm-target', type=float)
    parser.add_argument('--cm-tolerance', type=float, default=0.02)
    parser.add_argument('--design', choices=['lhs', 'sobol'], default='lhs')
    parser.add_argument('--bounds-file', type=Path,
                        help='Reuse exact limits from a previous pilot bounds.csv')
    parser.add_argument('--sample-file', type=Path,
                        help='Explicit parameter rows for direct surface evaluation')
    parser.add_argument('--bounds', choices=['pilot-narrow', 'repository'],
                        default='pilot-narrow',
                        help='Conservative pilot-only box, or unchanged repository bounds')
    parser.add_argument('--bounds-scale', type=float, default=1.0,
                        help='Multiply pilot half-widths; clipped to repository bounds (default: 1)')
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples must be positive')
    if (not np.isfinite(args.cl_tolerance) or args.cl_tolerance < 0
            or not np.isfinite(args.cm_tolerance) or args.cm_tolerance <= 0
            or (args.cm_target is not None and not np.isfinite(args.cm_target))):
        parser.error('Invalid CL/CM selection tolerances or target')
    if args.cl_tolerance > 0 and args.cm_target is None:
        parser.error('A positive --cl-tolerance requires --cm-target')
    if not np.isfinite(args.bounds_scale) or args.bounds_scale <= 0:
        parser.error('--bounds-scale must be finite and positive')
    if args.bounds == 'repository' and args.bounds_scale != 1:
        parser.error('--bounds-scale applies only to --bounds pilot-narrow')
    if args.sample_file and args.design != 'lhs':
        parser.error('--sample-file cannot be combined with Sobol sampling')
    settings = {
        'aoa_min': float(os.environ.get('CASE_AOA_MIN', '2')),
        'aoa_max': float(os.environ.get('CASE_AOA_MAX', '10')),
        'aoa_n_points': int(os.environ.get('CASE_AOA_N_POINTS', '30')),
        'mach': float(os.environ.get('CASE_MACH', '0.2')),
        'reynolds': float(os.environ.get('CASE_RE', '500000')),
        'cl_target': float(os.environ.get('CASE_CL_TARGET', '1.25')),
    }
    if (not all(np.isfinite(v) for v in settings.values())
            or settings['aoa_n_points'] < 2
            or settings['aoa_max'] <= settings['aoa_min']
            or settings['mach'] <= 0 or settings['reynolds'] <= 0):
        parser.error('Invalid operating-point settings')

    # Match the study's inverse reference, including failed fits if selected.
    with args.inverse.open(newline='', encoding='utf-8-sig') as stream:
        selected = [r for r in csv.DictReader(stream) if r['method'].lower() == 'parsec']
    if len(selected) != 1:
        raise ValueError('Expected exactly one PARSEC row in inverse selections')
    reference = json.loads(selected[0]['params_json'])
    os.environ['PARAM_REFERENCE_AIRFOIL'] = 'dae11'
    os.environ['PARAM_METHOD'] = 'parsec'
    os.environ['PARSEC_REFERENCE_PARAMS'] = json.dumps(reference)
    os.environ['DRELA_DAE11_CONSTRAINTS'] = '0'
    os.environ['CL_TARGET_TOLERANCE'] = str(args.cl_tolerance)
    for key in ('CM_SELECTION_TARGET', 'CM_SELECTION_TOLERANCE', 'GEOM_MIN_AREA',
                'GEOM_MIN_AREA_REFERENCE', 'GEOM_MIN_AREA_RATIO'):
        os.environ.pop(key, None)
    if args.cm_target is not None:
        os.environ['CM_SELECTION_TARGET'] = str(args.cm_target)
        os.environ['CM_SELECTION_TOLERANCE'] = str(args.cm_tolerance)

    from parameterizations import get_parameterization
    from core.fitness import _airfoil_geometry_is_valid
    from core.evaluation import _target_cl_rows

    method = get_parameterization('parsec')
    bounds = np.asarray(method.bounds, dtype=float)
    names = method.param_names
    if (bounds.shape != (len(names), 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 1] < bounds[:, 0])):
        raise ValueError('Invalid PARSEC bounds')
    repository_bounds = bounds.copy()
    if args.bounds == 'pilot-narrow':
        # Near-nose lower-crest descriptors are strongly coupled in this DAE11 fit.
        # Keep the reference and any fixed genes; never enlarge repository bounds.
        half_widths = {
            'R_LE': 1e-6, 'X_UP': 0.005, 'Z_UP': 0.0005, 'Z_XXUP': 0.10,
            'X_LO': 5e-7, 'Z_LO': 5e-7, 'Z_XXLO': 0.003,
            'Z_TE': 0.0005, 'delta_Z_TE': 0.0,
            'alpha_TE': 0.02, 'beta_TE': 0.01,
        }
        center = np.asarray(method.reference, dtype=float)
        widths = np.array([half_widths[name] for name in names]) * args.bounds_scale
        bounds[:, 0] = np.maximum(bounds[:, 0], center - widths)
        bounds[:, 1] = np.minimum(bounds[:, 1], center + widths)
        if np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError('Pilot box does not overlap repository bounds')
    if args.bounds_file:
        saved = pd.read_csv(args.bounds_file)
        if saved['parameter'].tolist() != names:
            raise ValueError('Saved parameter order differs from current PARSEC')
        bounds = saved[['lower', 'upper']].to_numpy(dtype=float)
        if not np.isfinite(bounds).all() or np.any(bounds[:, 1] < bounds[:, 0]):
            raise ValueError('Invalid saved bounds')
    free = bounds[:, 1] > bounds[:, 0]
    base_size = args.samples
    if args.design == 'sobol':
        from SALib.sample.sobol import sample as sobol_sample
        if base_size < 2 or base_size & (base_size - 1) or free.sum() < 2:
            raise ValueError('Sobol requires a power-of-two base size and >=2 free parameters')
        problem = {'num_vars': int(free.sum()),
                   'names': np.asarray(names)[free].tolist(),
                   'bounds': bounds[free].tolist()}
        sampled_free = sobol_sample(problem, base_size, calc_second_order=True,
                                    scramble=True, seed=args.seed)
        args.samples = len(sampled_free)
    binary = None
    if not args.geometry_only:
        executable = os.environ.get('RAIFOIL_CPU_BIN', str(Path.home() / 'rAIFoil_CPU_bin'))
        if args.backend == 'gpu':
            executable = os.environ.get('RAIFOIL_GPU_BIN', 'rAIFoil')
        binary = shutil.which(os.path.expanduser(executable))
        if not binary:
            raise FileNotFoundError(f'rAIFoil executable not found: {executable}')

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = (args.output or ROOT / 'studies' / f'parsec_validity_{stamp}').resolve()
    if ROOT / 'studies' not in output.parents:
        raise ValueError('Output must be a new directory beneath this repository studies/')
    output.mkdir(parents=True, exist_ok=False)
    geometry = output / 'geometry'
    geometry.mkdir()
    evaluation = output / 'evaluation'
    evaluation.mkdir()
    print(f'Output: {output}', flush=True)
    print(f'{args.samples} {args.design} samples; {int(free.sum())} free dimensions', flush=True)
    print('Fixed: ' + ', '.join(np.asarray(names)[~free]), flush=True)
    print(f'Bounds: {args.bounds}; requested scale: {args.bounds_scale:g}; '
          'actual limits saved in bounds.csv', flush=True)

    # Independent stratified sampling only in nonzero-width dimensions.
    rng = np.random.default_rng(args.seed)
    samples = np.tile(bounds[:, 0], (args.samples, 1))
    if args.design == 'sobol':
        samples[:, free] = sampled_free
    else:
        for j in np.flatnonzero(free):
            unit = (rng.permutation(args.samples) + rng.random(args.samples)) / args.samples
            samples[:, j] += unit * (bounds[j, 1] - bounds[j, 0])
    if args.sample_file:
        supplied = pd.read_csv(args.sample_file)
        samples = supplied[names].to_numpy(dtype=float)
        if (samples.shape != (args.samples, len(names)) or not np.isfinite(samples).all()
                or np.any(samples < bounds[:, 0] - 1e-12)
                or np.any(samples > bounds[:, 1] + 1e-12)):
            raise ValueError('Explicit samples must match count and lie inside saved bounds')
    data = pd.DataFrame(samples, columns=names)
    data.insert(0, 'Airfoil_idx', np.arange(1, args.samples + 1))
    data['status'] = 'pending'
    data['detail'] = ''
    for column in ('AOA', 'CL', 'CD', 'CMZ', 'sweep_cl_min', 'sweep_cl_max'):
        data[column] = np.nan
    data['geometry_valid'] = False
    data['cl_target_reached'] = False
    pd.DataFrame({'parameter': names, 'reference': method.reference,
                  'lower': bounds[:, 0], 'upper': bounds[:, 1], 'free': free,
                  'repository_lower': repository_bounds[:, 0],
                  'repository_upper': repository_bounds[:, 1]}).to_csv(
                      output / 'bounds.csv', index=False)
    metadata = dict(settings, samples=args.samples, seed=args.seed, backend=args.backend,
                    cl_tolerance=args.cl_tolerance, cm_selection_target=args.cm_target,
                    cm_selection_tolerance=args.cm_tolerance,
                    design='explicit' if args.sample_file else args.design, base_size=base_size,
                    sample_file=str(args.sample_file.resolve()) if args.sample_file else None,
                    bounds_file=str(args.bounds_file.resolve()) if args.bounds_file else None,
                    bounds_preset=args.bounds, bounds_scale=args.bounds_scale,
                    binary=binary, inverse=str(args.inverse.resolve()),
                    inverse_row=selected[0], geometry_precision_decimals=6,
                    free_dimensions=int(free.sum()), environment={
                        k: v for k, v in os.environ.items()
                        if k.startswith(('PARSEC_', 'GEOM_INTERSECTION_', 'DRELA_DAE11_',
                                         'CL_TARGET_', 'CM_SELECTION_', 'PARAM_REFERENCE_'))})
    metadata['source_sha256'] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), ROOT / 'parameterizations/parsec.py',
                  ROOT / 'core/fitness.py', ROOT / 'core/evaluation.py')}
    (output / 'settings.json').write_text(json.dumps(metadata, indent=2) + '\n')

    def save():
        data.to_csv(output / 'pilot_samples.csv', index=False)
        valid = data.loc[data['status'] == 'valid_cd', 'CD']
        summary = {'n_samples': args.samples,
                   'n_geometry_valid': int(data['geometry_valid'].sum()),
                   'n_target_reached': int(data['cl_target_reached'].sum()),
                   'n_valid_cd': len(valid),
                   'geometry_valid_fraction': float(data['geometry_valid'].mean()),
                   'valid_cd_fraction': len(valid) / args.samples,
                   'status_counts': {str(k): int(v) for k, v in data['status'].value_counts().items()},
                   'cd_quantiles': {str(k): float(v) for k, v in valid.quantile(
                       [0, .01, .05, .5, .95, .99, 1]).dropna().items()}}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        return summary

    for i, params in enumerate(samples):
        path = geometry / f'airfoil_{i + 1}.dat'
        try:
            coordinates = np.asarray(method.decode(params), dtype=float)
            if (coordinates.ndim != 2 or coordinates.shape[1] != 2
                    or len(coordinates) < 5 or not np.isfinite(coordinates).all()):
                raise ValueError('Invalid decoded coordinate array')
            np.savetxt(path, coordinates, fmt='%.6f', header='X Z', comments='')
        except Exception as exc:
            data.at[i, 'status'] = 'decode_failed'
            data.at[i, 'detail'] = str(exc)
            path.unlink(missing_ok=True)
            continue
        if not _airfoil_geometry_is_valid(str(path), minimum_area=None):
            data.at[i, 'status'] = 'geometry_invalid'
            path.unlink()
        else:
            data.at[i, 'geometry_valid'] = True
            data.at[i, 'status'] = 'not_evaluated'
        if (i + 1) % 512 == 0:
            print(f'Geometry checked: {i + 1}/{args.samples}', flush=True)
    save()
    good = data.index[data['geometry_valid']]
    if len(good) and not args.geometry_only:
        step = (settings['aoa_max'] - settings['aoa_min']) / (settings['aoa_n_points'] - 1)
        entries = dict(GEOMETRY_FOLDER=geometry, AOA_MIN=settings['aoa_min'],
                       AOA_MAX=settings['aoa_max'], AOA_STEP=f'{step:.16g}',
                       MACH_MIN=settings['mach'], MACH_MAX=settings['mach'], MACH_STEP=settings['mach'],
                       REYNOLDS_MIN=settings['reynolds'], REYNOLDS_MAX=settings['reynolds'],
                       REYNOLDS_STEP=settings['reynolds'], CI_LEVEL=.95, OUTPUT_FILE='DD_80',
                       OUTPUT_FOLDER=evaluation, OUTPUT_FORMAT='csv')
        input_path = output / 'input.txt'
        input_path.write_text(''.join(f'{k} = {v}\n' for k, v in entries.items()))
        print(f'Evaluating {len(good)} valid geometries; log: {output / "rAIFoil.log"}', flush=True)
        with (output / 'rAIFoil.log').open('w') as log:
            result = subprocess.run([binary, '-i', str(input_path)], cwd=ROOT,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            data.loc[good, 'status'] = 'solver_failed'
            save()
            raise RuntimeError(f'rAIFoil exited {result.returncode}; inspect {output / "rAIFoil.log"}')
        for i in good:
            path = evaluation / f'DD_80_airfoil_{i + 1}.csv'
            try:
                sweep = pd.read_csv(path)
                for column in ('AOA', 'CL', 'CD'):
                    sweep[column] = pd.to_numeric(sweep[column], errors='coerce')
                data.at[i, 'sweep_cl_min'] = sweep['CL'].min()
                data.at[i, 'sweep_cl_max'] = sweep['CL'].max()
                sweep.insert(0, 'Airfoil_idx', i + 1)
                row = _target_cl_rows(sweep, settings['cl_target']).iloc[0]
                reached = str(row.get('CL_target_reached', False)).lower() == 'true'
                data.at[i, 'cl_target_reached'] = reached
                for column in ('AOA', 'CL', 'CD', 'CMZ'):
                    data.at[i, column] = row.get(column, np.nan)
                if not reached:
                    data.at[i, 'status'] = 'target_cl_not_reached'
                elif (np.isfinite([row['AOA'], row['CL'], row['CD']]).all()
                      and row['CD'] > 0):
                    data.at[i, 'status'] = 'valid_cd'
                else:
                    data.at[i, 'status'] = 'invalid_target_output'
            except Exception as exc:
                data.at[i, 'status'] = 'evaluation_missing_or_malformed'
                data.at[i, 'detail'] = str(exc)
    summary = save()
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Return summary.json and bounds.csv from {output}')


if __name__ == '__main__':
    main()
