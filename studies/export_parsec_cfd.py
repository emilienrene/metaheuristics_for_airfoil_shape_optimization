"""Export X_UP/Z_UP grids about the final unconstrained leader for CFD."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from parsec_pair_surfaces import include_rounded_center


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'studies/parsec_evolution_inputs')
    parser.add_argument('--history', type=Path, help='Defaults to inputs/history.csv')
    parser.add_argument('--grids', type=int, nargs='+', default=[22])
    parser.add_argument('--max-cases', type=int, default=1000)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default=os.environ.get('RAIFOIL_BACKEND', 'cpu'))
    args = parser.parse_args()
    plot_script = Path(__file__).with_name('plot_cfd_comparison.py')
    if not plot_script.is_file():
        raise FileNotFoundError(f'Upload the portable plotting script too: {plot_script}')
    if (len(set(args.grids)) != len(args.grids) or min(args.grids) < 2
            or sum(n*n for n in args.grids) > args.max_cases or args.max_cases > 1000):
        parser.error('Use unique grids >=2 with sum(n*n) <= max-cases <= 1000')
    source = args.inputs.resolve()
    history_path = (args.history or source / 'history.csv').resolve()
    history = pd.read_csv(history_path, low_memory=False)
    h = history.loc[history['case'].eq('unconstrained')].copy()
    h['generation'] = pd.to_numeric(h.generation, errors='raise')
    if h.empty:
        raise ValueError('History contains no unconstrained run; pass its combined or case history with --history')
    for field in ('optimization_directory', 'opt_directory', 'seed', 'optimizer'):
        if field in h and h[field].dropna().nunique() > 1:
            raise ValueError(f'History contains multiple unconstrained runs ({field}); select one history')
    generation = h.generation.max()
    chosen = h.loc[h.generation.eq(generation) & pd.to_numeric(h.selection_rank).eq(1)]
    if len(chosen) != 1:
        raise ValueError('Expected exactly one selected leader at the final unconstrained generation')
    row = chosen.iloc[0]
    if (str(row.get('evaluation_valid', False)).lower() not in ('true', 'yes', '1')
            or not np.isfinite(row.CD) or row.CD <= 0):
        raise ValueError('Final unconstrained leader has no valid aerodynamic evaluation')
    print(f'Using UNCONSTRAINED final generation {int(generation)}, recorded CD={row.CD:.10g}', flush=True)
    meta = json.loads((source / 'surface_settings.json').read_text())
    settings = meta['operating_settings']
    bounds = pd.read_csv(source / 'bounds.csv')
    names = bounds.parameter.tolist()
    center = row[names].to_numpy(dtype=float)
    if not np.isfinite(center).all():
        raise ValueError('Final genotype contains nonfinite values')
    bounds, adjustments = include_rounded_center(bounds, center)
    for name in ('X_UP', 'Z_UP'):
        b = bounds.loc[bounds.parameter.eq(name)].iloc[0]
        if b.upper <= b.lower:
            raise ValueError(f'{name} must have nonzero bounds')
    inverse = Path(settings['inverse'])
    if not inverse.is_file():
        raise FileNotFoundError(inverse)
    import csv
    with inverse.open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['method'].lower() == 'parsec']
    if rows != [settings['inverse_row']]:
        raise ValueError('Inverse reference differs from saved study')
    samples, mapping = [], []
    a, b = names.index('X_UP'), names.index('Z_UP')
    for n in args.grids:
        x = np.linspace(bounds.lower.iloc[a], bounds.upper.iloc[a], n)
        y = np.linspace(bounds.lower.iloc[b], bounds.upper.iloc[b], n)
        for i, yy in enumerate(y):
            for j, xx in enumerate(x):
                params = center.copy()
                params[a], params[b] = xx, yy
                samples.append(params)
                mapping.append({'Airfoil_idx': len(samples), 'grid_size': n, 'row': i, 'column': j})
    output = ROOT / 'studies' / ('parsec_cfd_export_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    output.mkdir()
    pd.DataFrame(samples, columns=names).to_csv(output / 'sample_parameters.csv', index=False)
    bounds.to_csv(output / 'bounds.csv', index=False)
    chosen.to_csv(output / 'final_unconstrained_leader.csv', index=False)
    manifest = pd.DataFrame(mapping)
    manifest.to_csv(output / 'sampling.csv', index=False)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(('PARSEC_', 'DRELA_DAE11_', 'GEOM_', 'CL_TARGET_', 'CM_SELECTION_', 'PARAM_REFERENCE_')):
            env.pop(key)
    env.update(settings['environment'])
    for key, field in [('CASE_AOA_MIN', 'aoa_min'), ('CASE_AOA_MAX', 'aoa_max'),
                       ('CASE_AOA_N_POINTS', 'aoa_n_points'), ('CASE_MACH', 'mach'),
                       ('CASE_RE', 'reynolds'), ('CASE_CL_TARGET', 'cl_target')]:
        env[key] = str(settings[field])
    provenance = {'history': str(history_path), 'history_sha256': sha(history_path),
                  'generation': int(generation), 'selection': 'final generation leader, not historic best',
                  'fixed_genotype': dict(zip(names, center)), 'bounds_roundoff_adjustments': adjustments,
                  'settings_source': str(source), 'grids': args.grids, 'candidate_count': len(samples),
                  'operating_conditions_source': 'saved surface operating_settings; exact CL, no CM selection',
                  'parameterization_source_sha256': sha(ROOT / 'parameterizations/parsec.py')}
    write_json(output / 'export_settings.json', provenance)
    print(f'Export: {output}\nCandidates: {len(samples)}; AoA sweep points per candidate: {settings["aoa_n_points"]}', flush=True)
    subprocess.run([sys.executable, str(ROOT / 'studies/parsec_validity_pilot.py'),
                    '--samples', str(len(samples)), '--backend', args.backend,
                    '--cl-tolerance', '0', '--bounds-file', str(output / 'bounds.csv'),
                    '--sample-file', str(output / 'sample_parameters.csv'), '--inverse', str(inverse),
                    '--output', str(output / 'screening')], cwd=ROOT, env=env, check=True)
    result = pd.read_csv(output / 'screening/pilot_samples.csv')
    manifest = manifest.merge(result, on='Airfoil_idx', validate='one_to_one')
    manifest['cfd_geometry'] = ''
    for i, item in manifest.iterrows():
        if item.status != 'valid_cd':
            continue
        if not np.isfinite([item.AOA, item.CL, item.CD, item.CMZ]).all():
            manifest.at[i, 'status'] = 'nonfinite_operating_point'
            continue
        n, idx = int(item.grid_size), int(item.Airfoil_idx)
        folder = output / f'grid_{n:02d}x{n:02d}' / f'case_{int(item.row):03d}_{int(item.column):03d}'
        folder.mkdir(parents=True)
        geometry = folder / 'airfoil.dat'
        shutil.copy2(output / 'screening/geometry' / f'airfoil_{idx}.dat', geometry)
        coords = np.loadtxt(geometry, skiprows=1)
        details = {
            'schema_version': 1, 'case_id': idx,
            'sampling': {'pair': ['X_UP', 'Z_UP'], 'grid_size': n, 'row': int(item.row),
                         'column': int(item.column), 'uniform_grid': True,
                         'parameters': {name: float(item[name]) for name in names},
                         'parameter_angles_unit': 'radian', 'fixed_parameters_from_generation': int(generation)},
            'geometry': {'file': 'airfoil.dat', 'sha256': sha(geometry), 'columns': ['x/c', 'z/c'],
                         'header': 'X Z', 'coordinate_system': 'unrotated airfoil coordinates',
                         'point_count': len(coords), 'coordinate_decimals': 6,
                         'chord_m': None, 'order': 'upper TE to LE to lower TE'},
            'flow': {'mach': float(settings['mach']), 'reynolds_chord': float(settings['reynolds']),
                     'cl_target': float(settings['cl_target']), 'cl_target_tolerance': 0.0,
                     'aoa_deg': float(item.AOA), 'aoa_rad': float(np.deg2rad(item.AOA)),
                     'aoa_selection': 'rAIFoil sweep interpolation at target CL; no CM constraint',
                     'aoa_convention': 'rAIFoil AOA relative to supplied unrotated geometry',
                     'temperature_K': None, 'pressure_Pa': None, 'density_kg_m3': None,
                     'dynamic_viscosity_Pa_s': None, 'velocity_m_s': None},
            'raifoil_prediction': {'CL': float(item.CL), 'CD': float(item.CD), 'CMZ': float(item.CMZ),
                                   'is_cfd_result': False, 'backend': args.backend,
                                   'sweep_aoa_min_deg': settings['aoa_min'],
                                   'sweep_aoa_max_deg': settings['aoa_max'],
                                   'sweep_points': settings['aoa_n_points']},
            'cfd_setup_required': {'turbulence_model': None, 'transition_model': None,
                                   'freestream_turbulence': None, 'wall_conditions': None,
                                   'domain_and_mesh': None, 'moment_reference': None,
                                   'note': 'Specify dimensional conditions consistently with Mach and Reynolds. CFD CL may differ at this surrogate-selected AoA.'},
            'validation': {'geometry_valid': True, 'surrogate_target_cl_reached': True,
                           'drela_constraints_enforced': False},
            'provenance': provenance,
        }
        write_json(folder / 'airfoil.json', details)
        manifest.at[i, 'cfd_geometry'] = str(geometry.relative_to(output))
    manifest.to_csv(output / 'manifest.csv', index=False)
    manifest.loc[manifest.cfd_geometry.eq('')].to_csv(output / 'excluded_cases.csv', index=False)
    grid_columns = ['Airfoil_idx', 'grid_size', 'row', 'column', *names, 'cfd_geometry']
    grid = manifest[grid_columns].rename(columns={'Airfoil_idx': 'case_id'})
    grid.to_csv(output / 'grid.csv', index=False)
    aero = manifest[['Airfoil_idx', 'status', 'AOA', 'CL', 'CD', 'CMZ']].rename(
        columns={'Airfoil_idx': 'case_id', 'AOA': 'aoa_deg'})
    aero['mach'], aero['reynolds_chord'] = settings['mach'], settings['reynolds']
    aero.to_csv(output / 'raifoil_results.csv', index=False)
    template = aero.loc[manifest.cfd_geometry.ne(''), ['case_id', 'aoa_deg', 'mach', 'reynolds_chord']].copy()
    template['status'] = 'pending'
    for name in ('CL', 'CD', 'CMZ'):
        template[name] = np.nan
    template.to_csv(output / 'cfd_results.csv', index=False)
    write_json(output / 'metadata.json', {
        'schema_version': 1, 'study_case': 'unconstrained', 'pair': ['X_UP', 'Z_UP'],
        'generation': int(generation), 'center_parameters': dict(zip(names, center)),
        'center_recorded_cd': float(row.CD), 'center_recorded_aoa_deg': float(row.AOA),
        'grids': args.grids, 'flow': {'mach': settings['mach'], 'reynolds_chord': settings['reynolds'],
                                     'target_cl': settings['cl_target']},
        'comparison': 'same geometry, Mach, Reynolds and rAIFoil-selected AoA; CFD CL is not prescribed',
        'paths': {'grid': 'grid.csv', 'raifoil': 'raifoil_results.csv', 'cfd': 'cfd_results.csv'},
        'missing_physical_inputs': ['chord_m', 'temperature_K', 'pressure_Pa', 'viscosity',
                                    'turbulence_and_transition_models', 'moment_reference'],
    })
    shutil.copy2(plot_script, output / 'plot_comparison.py')
    (output / 'README.txt').write_text(
        'Portable unconstrained PARSEC X_UP/Z_UP comparison\n\n'
        'Each grid case has airfoil.dat and airfoil.json. Coordinates are x/c,z/c; '
        'do not apply AoA twice. Supply dimensional and turbulence settings before CFD.\n'
        'Fill cfd_results.csv: preserve case_id, record actual aoa_deg, mach, reynolds_chord, '
        'CL, CD, CMZ. Set status=ok only after CFD convergence. Leave others pending or failed.\n'
        'Run python3 plot_comparison.py from anywhere. Requires numpy pandas matplotlib.\n'
        'For multiple grids pass --grid-size 22. No rAIFoil or optimizer code is needed.\n'
        'The comparison checks matching operating conditions. CFD CL can differ from target.\n'
        'No constraint hatching: this is the unconstrained study. Failed cases remain holes.\n'
        'Absolute paths in provenance are descriptive only, not runtime dependencies.\n', encoding='utf-8')
    archive = output.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as bundle:
        for path in sorted(output.iterdir()):
            if path.name != 'screening':
                bundle.add(path, arcname=f'{output.name}/{path.name}')
    print(f'Portable archive (raw screening sweeps excluded): {archive}', flush=True)
    print(f'Exported {manifest.cfd_geometry.ne("").sum()} CFD cases; exclusions: {manifest.cfd_geometry.eq("").sum()}.\n{output}', flush=True)


if __name__ == '__main__':
    main()
