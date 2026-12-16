"""Run five DAE11 PSO studies and package same-angle CFD inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = ('parsec', 'cst', 'bspline', 'hickshenne', 'ffd')
FLOW = dict(mach=0.2, reynolds_chord=500000, cl_target=1.25, cl_target_tolerance=0.)
SWEEP = dict(sweep_aoa_min_deg=2, sweep_aoa_max_deg=10, sweep_points=30)
CONTRACT = """# CFD studies: DAE11 surrogate error over PSO iterations

Use manifest.csv as the case list. Each case_id identifies one method and generation.
Check geometry SHA-256 against airfoil.json. Read the coordinate header; preserve the
shape and orientation. Use the local validated CFD workflow. Resolve missing physical,
mesh and turbulence settings before launch and document them consistently across cases.
Null values are unspecified, not zero.

Run each case at its supplied aoa_deg, Mach 0.2 and chord Reynolds number 500000.
Do not trim CFD to CL=1.25: only rAIFoil selected the angle at that target.
Apply incidence once. Record actual flow conditions and converged CL, CD and CMZ
(document moment convention); use cfd_results.csv, preserving case_id. Keep failed
cases explicitly flagged with missing coefficients. Do not overwrite surrogate results.

Join by case_id, never by row order. For each method compare all 250 generation-best
CD values in convergence.csv against the 30 CFD points at their actual generations.
Generation zero is excluded. No cumulative minimum. Signed drag error in counts is
10000*(CD_CFD-CD_rAIFoil); also report CL_CFD-CL_rAIFoil. Positive drag error means
the surrogate underpredicted drag. This is a same-angle comparison, not equal-lift CFD.
One seed per method describes these trajectories only. No optimizer or rAIFoil needed.
"""


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def export(method, history, out, settings):
    d = pd.read_csv(history, low_memory=False)
    best = d.loc[d.selection_rank.eq(1) & d.generation.between(1, 250)].sort_values('generation')
    if best.generation.tolist() != list(range(1, 251)) or best.optimization_directory.nunique() != 1:
        raise ValueError(f'{method}: expected one ranked winner for each generation 1..250')
    if not (best.optimizer.eq('pso') & best.seed.eq(settings['seed']) &
            best.case.eq('unconstrained') & best.evaluation_valid.eq(True) &
            best.CD.gt(0) & best.CL.sub(1.25).abs().lt(1e-6) &
            best.AOA.between(2, 10)).all() or not np.isfinite(best[['AOA','CL','CD','CMZ']]).all().all():
        raise ValueError(f'{method}: unexpected run or invalid operating point')
    dest = out / method
    dest.mkdir(exist_ok=True)
    curve = best[['generation','Airfoil_idx','AOA','CL','CD','CMZ']].copy()
    curve['case_id'] = method + '_gen_' + curve.generation.astype(str)
    curve['sampled'] = curve.generation.isin(settings['generations'])
    curve.to_csv(dest / 'convergence.csv', index=False)
    opt = Path(best.optimization_directory.iloc[0])
    records = []
    for row in curve.loc[curve.sampled].itertuples():
        gen, idx = int(row.generation), int(row.Airfoil_idx)
        folder = dest / f'gen_{gen}'
        folder.mkdir(exist_ok=True)
        dat = folder / 'airfoil.dat'
        shutil.copyfile(opt / f'generation_{gen}' / f'airfoil_{idx}.dat', dat)
        coords = np.loadtxt(dat, skiprows=1)
        if coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all():
            raise ValueError(f'Invalid geometry: {dat}')
        flow = dict(FLOW, aoa_deg=row.AOA, aoa_rad=np.deg2rad(row.AOA),
                    aoa_convention='rAIFoil AOA relative to supplied unrotated geometry',
                    aoa_selection='Exact CL interpolation without CM constraint',
                    temperature_K=None, pressure_Pa=None, density_kg_m3=None,
                    dynamic_viscosity_Pa_s=None, velocity_m_s=None)
        prediction = dict(SWEEP, CL=row.CL, CD=row.CD, CMZ=row.CMZ,
                          backend=settings['backend'], is_cfd_result=False)
        write_json(folder / 'airfoil.json', dict(case_id=row.case_id, method=method,
            generation=gen, optimizer='pso', seed=settings['seed'], Airfoil_idx=idx,
            source_run=opt.name, flow=flow, raifoil_prediction=prediction,
            geometry=dict(file=dat.name, sha256=hashlib.sha256(dat.read_bytes()).hexdigest(),
                          columns=['x/c','z/c'], point_count=len(coords), chord_m=None,
                          header=dat.read_text().splitlines()[0]),
            cfd_setup_required=dict(turbulence_model=None, transition_model=None,
                freestream_turbulence=None, wall_conditions=None, domain_and_mesh=None,
                moment_reference=None)))
        records.append(dict(case_id=row.case_id, method=method, generation=gen,
                            geometry=dat.relative_to(out).as_posix(),
                            sidecar=(folder/'airfoil.json').relative_to(out).as_posix(),
                            aoa_deg=row.AOA, CL=row.CL, CD=row.CD, CMZ=row.CMZ, **FLOW))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=958258)
    parser.add_argument('--samples', type=int, default=30, choices=range(2,251), metavar='N')
    args = parser.parse_args()
    work, out = HERE/'error_study_runs', HERE/'error_study'
    if out.exists():
        raise FileExistsError('Existing error_study export; refusing to overwrite')
    if 'PARAMETER_HISTORY_FILE' not in (ROOT/'run_rank.py').read_text() or not (HERE/'track_parameter_history.py').is_file():
        raise RuntimeError('Install run_rank.py and studies/track_parameter_history.py with history support')
    settings = dict(seed=args.seed, backend=os.getenv('RAIFOIL_BACKEND','cpu'),
                    optimizer='pso', methods=METHODS, case='unconstrained',
                    population=100, iterations=250, flow=FLOW, sweep=SWEEP,
                    generations=np.rint(np.linspace(1,250,args.samples)).astype(int).tolist())
    work.mkdir(exist_ok=True)
    config = work/'settings.json'
    if config.exists() and json.loads(config.read_text()) != json.loads(json.dumps(settings)):
        raise ValueError('Existing study settings differ')
    write_json(config, settings)
    stage = work/'package'
    stage.mkdir(exist_ok=True)
    records = []
    for method in METHODS:
        history = work/f'{method}.csv'
        run = work/method
        done = work/f'{method}.done'
        if not done.exists():
            if run.exists() or history.exists():
                raise RuntimeError(f'Inspect incomplete run before retrying: {run}')
            env = dict(os.environ, CASE_RESULTS_ROOT=str(run), CASE_STUDY_CASES='unconstrained',
                       CASE_MATRIX_CASES=method+':pso', CASE_MATRIX_METHODS=method,
                       CASE_MATRIX_OPTIMIZERS='pso', CASE_NUM_GEN='250', CASE_POP_SIZE='100',
                       CASE_AOA_MIN='2', CASE_AOA_MAX='10', CASE_AOA_N_POINTS='30',
                       CASE_MACH='0.2', CASE_RE='500000', CASE_CL_TARGET='1.25',
                       STUDY_SEED=str(args.seed), RAIFOIL_BACKEND=settings['backend'],
                       GEN0_CANDIDATE_POOL_SIZE='0', GEN0_MIN_FEASIBLE_FRACTION='0',
                       PARAMETER_HISTORY_CASE='unconstrained', PARAMETER_HISTORY_FILE=str(history),
                       OPTIMIZER_PLOT='0', CASE_PLOT_AFTER='0')
            env.pop('PARSEC_STUDY_BOUNDS_FILE', None)
            subprocess.run(['bash','studies/run_drela_dae11_one_point.sh'], cwd=ROOT, env=env, check=True)
            done.touch()
        records.extend(export(method, history, stage, settings))
    manifest = pd.DataFrame(records)
    if manifest.case_id.nunique() != len(METHODS)*args.samples:
        raise ValueError('Incomplete export')
    manifest.to_csv(stage/'manifest.csv', index=False)
    manifest[['case_id','aoa_deg','mach','reynolds_chord']].assign(
        status='pending', CL='', CD='', CMZ='').to_csv(stage/'cfd_results.csv', index=False)
    write_json(stage/'study_settings.json', settings)
    (stage/'CFD_CONTRACT.md').write_text(CONTRACT)
    stage.rename(out)
    print(f'CFD folder ready: {out}')


if __name__ == '__main__':
    main()
