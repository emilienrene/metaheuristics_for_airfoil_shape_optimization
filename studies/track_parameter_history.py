"""Read-only observer of the just-ranked population; one row per evaluated member."""
import os
from pathlib import Path

import numpy as np
import pandas as pd


def record_history(current_gen):
    from core.paths import latest_opt_dir, design_space_dir
    from core.fitness import _primary_cd_eval_dir
    opt = latest_opt_dir()
    ranked = pd.read_csv(Path(_primary_cd_eval_dir(opt)) / 'DD_80_combined.csv')
    population = pd.read_csv(Path(design_space_dir(opt)) / 'population.csv')
    genes = [c for c in population if c not in ('Airfoil_idx', 'particle_id')]
    ranked = ranked.copy()
    ranked['selection_rank'] = np.arange(1, len(ranked) + 1)
    fields = [c for c in ranked if c in ('Airfoil_idx', 'selection_rank', 'AOA', 'CL',
              'CD', 'CMZ', 'cost', 'selection_cost', 'evaluation_valid', 'geometry_valid')
              or c.startswith(('dae11_', 'CL_target_', 'CM_target_'))]
    history = ranked[fields].merge(population[['Airfoil_idx'] + genes],
                                  on='Airfoil_idx', validate='one_to_one', sort=False)
    history.insert(0, 'generation', current_gen - 1)
    history.insert(0, 'case', os.environ['PARAMETER_HISTORY_CASE'])
    history['optimizer'] = os.environ.get('OPTIMIZER', '')
    history['seed'] = os.environ.get('STUDY_SEED', '')
    history['optimization_directory'] = str(Path(opt).resolve())
    history['generation_best'] = history.selection_rank.eq(1)
    path = Path(os.environ['PARAMETER_HISTORY_FILE'])
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    if exists:
        previous = pd.read_csv(path, usecols=['generation'])
        if previous.generation.eq(current_gen - 1).any():
            raise RuntimeError('Generation already recorded; refusing duplicate history')
        columns = pd.read_csv(path, nrows=0).columns
        extra = [c for c in history if c not in columns]
        missing = [c for c in columns if c not in history]
        # Optional diagnostics may appear or disappear between populations.
        required = {'Airfoil_idx', 'selection_rank', 'AOA', 'CL', 'CD', 'CMZ',
                    'evaluation_valid', 'generation', 'case', *genes}
        if required.intersection(extra + missing):
            raise RuntimeError(f'History fields changed: added={extra}, missing={missing}')
        if extra:
            import csv
            temp = path.with_suffix('.csv.tmp')
            with path.open(newline='') as src, temp.open('w', newline='') as dst:
                reader = csv.reader(src)
                writer = csv.writer(dst)
                writer.writerow(next(reader) + extra)
                for row in reader:
                    writer.writerow(row + [''] * len(extra))
            temp.replace(path)
        history = history.reindex(columns=list(columns) + extra)
    history.to_csv(path, mode='a', header=not exists, index=False)
