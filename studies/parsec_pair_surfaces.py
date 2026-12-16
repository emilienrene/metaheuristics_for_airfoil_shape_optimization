"""Direct CD surfaces for three PARSEC pairs; other genes fixed at reference.

python3 studies/parsec_pair_surfaces.py --backend cpu
python3 studies/parsec_pair_surfaces.py --plot-only studies/parsec_surfaces_TIMESTAMP
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONSTRAINTS = {'CMZ': (.053639, .02), 't33': (.128, .001),
               't90': (.014, .001), 'te_angle': (6.25, 2.5)}
PAIRS = [('X_UP', 'Z_UP'), ('X_UP', 'beta_TE'), ('Z_UP', 'beta_TE')]
LABELS = {'alpha_TE': r'$\alpha_{\mathrm{TE}}$ (deg)',
          'X_UP': r'$x_{\mathrm{up}}/c$',
          'beta_TE': r'$\beta_{\mathrm{TE}}$ (deg)',
          'Z_UP': r'$z_{\mathrm{up}}/c$', 'Z_XXLO': r'$Z_{\mathrm{XX,lo}}$',
          'R_LE': r'$r_{\mathrm{LE}}/c$'}

# Same original half-widths as the validity pilot, before any repository clipping.
HALF_WIDTHS = {'R_LE': 1e-6, 'X_UP': .005, 'Z_UP': .0005, 'Z_XXUP': .10,
               'X_LO': 5e-7, 'Z_LO': 5e-7, 'Z_XXLO': .003, 'Z_TE': .0005,
               'delta_Z_TE': 0., 'alpha_TE': .02, 'beta_TE': .01}
ZONE_COLORS = ['#e1eee8', '#555555', '#dfa64b', '#9359a3']
ZONE_LABELS = ['Target CL reached; valid CD', 'Target CL not reached in AoA sweep',
               'Invalid geometry / decode', 'Other evaluation failure']


def scaled_bounds(bounds, scale):
    result = bounds.copy()
    widths = result.parameter.map(HALF_WIDTHS).to_numpy() * scale
    if not np.isfinite(widths).all():
        raise ValueError('Unknown parameter in saved bounds')
    result['lower'] = np.maximum(result.repository_lower, result.reference - widths)
    result['upper'] = np.minimum(result.repository_upper, result.reference + widths)
    result['free'] = result.upper > result.lower
    if np.any(result.lower > result.upper):
        raise ValueError('Expanded box does not overlap repository bounds')
    return result


def zone_codes(subset):
    codes = np.full(len(subset), 3, dtype=int)
    codes[subset.status.isin(['geometry_invalid', 'decode_failed'])] = 2
    codes[subset.status.eq('target_cl_not_reached')] = 1
    codes[subset.status.eq('valid_cd') & np.isfinite(subset.CD) & subset.CD.gt(0)] = 0
    return codes


def display_values(name, values):
    return np.degrees(values) if name in ('alpha_TE', 'beta_TE') else values


def axis_with_anchor(lower, upper, count, anchor):
    axis = np.linspace(lower, upper, count)
    if anchor < lower or anchor > upper:
        raise ValueError('Optimum is outside surface bounds')
    if anchor != lower and anchor != upper:
        index = 1 + int(np.argmin(np.abs(axis[1:-1] - anchor)))
        axis[index] = anchor
        axis.sort()
    return axis


def include_rounded_center(bounds, center):
    """Account only for the optimizer's eight-decimal population serialization."""
    lower, upper = bounds.lower.to_numpy(), bounds.upper.to_numpy()
    excess = np.maximum(lower - center, center - upper)
    bad = ~np.isfinite(center) | (excess > 5.1e-9)
    if bad.any():
        details = '\n'.join(
            f'  {bounds.parameter.iloc[i]}: value={center[i]:.16g}, '
            f'bounds=[{lower[i]:.16g}, {upper[i]:.16g}], excess={excess[i]:.6g}'
            for i in np.flatnonzero(bad))
        raise ValueError('Final genotype exceeds bounds beyond 8-decimal rounding:\n' + details)
    adjustments = []
    result = bounds.copy()
    for i in np.flatnonzero(excess > 0):
        adjustments.append({'parameter': bounds.parameter.iloc[i],
                            'original_lower': float(lower[i]), 'original_upper': float(upper[i]),
                            'recorded_value': float(center[i]), 'excess': float(excess[i])})
    result['lower'] = np.minimum(lower, center)
    result['upper'] = np.maximum(upper, center)
    return result, adjustments


def clip_constraint_polygon(vertices, margins, keep_inside):
    """Clip a triangle at the interpolated zero normalized-violation contour."""
    output = []
    for i in range(len(vertices)):
        a, b = vertices[i - 1], vertices[i]
        ma, mb = margins[i - 1], margins[i]
        ina = ma <= 0 if keep_inside else ma >= 0
        inb = mb <= 0 if keep_inside else mb >= 0
        if ina != inb:
            output.append(a + (b - a) * (-ma / (mb - ma)))
        if inb:
            output.append(b)
    return output


def surface_cross_lines(faces, x_limits, y_limits, density=14):
    """Intersect polygons with diagonal planes; interpolate true 3D heights."""
    segments = []
    for face in faces:
        vertices = np.asarray(face)
        u = (vertices[:, 0] - x_limits[0]) / (x_limits[1] - x_limits[0])
        v = (vertices[:, 1] - y_limits[0]) / (y_limits[1] - y_limits[0])
        for values in (u + v, u - v):
            for index in range(int(np.ceil(values.min() * density)),
                               int(np.floor(values.max() * density)) + 1):
                level = index / density
                hits = []
                for i in range(len(vertices)):
                    j = (i + 1) % len(vertices)
                    a, b = values[i] - level, values[j] - level
                    if abs(a) < 1e-12:
                        hits.append(vertices[i])
                    if a * b < 0:
                        hits.append(vertices[i] + (vertices[j] - vertices[i]) * (-a / (b - a)))
                unique = []
                for point in hits:
                    if not any(np.allclose(point, other, rtol=0, atol=1e-12) for other in unique):
                        unique.append(point)
                if len(unique) >= 2:
                    segments.append([unique[0], unique[-1]])
    return segments


def classify_constraints(data, limits):
    known = np.ones(len(data), dtype=bool)
    feasible = np.ones(len(data), dtype=bool)
    for name, (target, tolerance) in limits.items():
        values = pd.to_numeric(data[name], errors='coerce').to_numpy()
        known &= np.isfinite(values)
        passed = np.isfinite(values) & (np.abs(values - target) <= tolerance + 1e-12)
        data[f'{name}_within_constraints'] = passed
        feasible &= passed
    data['constraints_known'] = known
    data['within_constraints'] = feasible & data.status.eq('valid_cd').to_numpy()
    return data


def add_geometry_metrics(folder, data):
    cache = folder / 'geometry_metrics.csv'
    if cache.is_file():
        metrics = pd.read_csv(cache)
        if not np.array_equal(metrics.Airfoil_idx, data.Airfoil_idx):
            raise ValueError('Geometry metrics cache does not match samples')
    else:
        from core.fitness import _dae11_geometry_metrics
        rows = []
        for count, row in enumerate(data.itertuples(index=False), 1):
            record = {'Airfoil_idx': row.Airfoil_idx, 't33': np.nan,
                      't90': np.nan, 'te_angle': np.nan, 'metric_error': ''}
            path = folder / 'evaluation_run/geometry' / f'airfoil_{row.Airfoil_idx}.dat'
            if path.is_file():
                try:
                    measured = _dae11_geometry_metrics(str(path))
                    record.update({key: measured[key] for key in ('t33', 't90', 'te_angle')})
                except Exception as exc:
                    record['metric_error'] = str(exc)
            rows.append(record)
            if count % 5000 == 0:
                print(f'Constraint metrics: {count}/{len(data)}', flush=True)
        metrics = pd.DataFrame(rows)
        metrics.to_csv(cache, index=False)
    return data.merge(metrics, on='Airfoil_idx', validate='one_to_one')


def reselect_operating_points(folder, cl_tolerance):
    """Reprocess saved sweeps, preserving original evaluation and selection files."""
    from core.evaluation import _target_cl_rows
    meta_path = folder / 'surface_settings.json'
    meta = json.loads(meta_path.read_text())
    settings = meta['operating_settings']
    limits = meta.get('constraints', CONSTRAINTS)
    target, cm_tolerance = limits['CMZ']
    data = pd.read_csv(folder / 'evaluation_run/pilot_samples.csv')
    eligible = data.geometry_valid.astype(str).str.lower().isin(['true', 'yes', '1'])
    sweep_dir = folder / 'evaluation_run/evaluation'
    missing = [int(i) for i in data.loc[eligible, 'Airfoil_idx']
               if not (sweep_dir / f'DD_80_airfoil_{int(i)}.csv').is_file()]
    if missing:
        raise RuntimeError(f'{len(missing)} raw sweeps are missing (first IDs: {missing[:5]}). '
                           'No operating points changed; restore sweep CSVs first.')
    overrides = {'CL_TARGET_TOLERANCE': str(cl_tolerance),
                 'CM_SELECTION_TARGET': str(target),
                 'CM_SELECTION_TOLERANCE': str(cm_tolerance)}
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        for count, i in enumerate(data.index[eligible], 1):
            idx = int(data.at[i, 'Airfoil_idx'])
            sweep = pd.read_csv(sweep_dir / f'DD_80_airfoil_{idx}.csv')
            for column in ('AOA', 'CL', 'CD', 'CMZ'):
                sweep[column] = pd.to_numeric(sweep[column], errors='coerce')
            sweep.insert(0, 'Airfoil_idx', idx)
            row = _target_cl_rows(sweep, settings['cl_target']).iloc[0]
            reached = str(row.get('CL_target_reached', False)).lower() == 'true'
            data.at[i, 'cl_target_reached'] = reached
            for column in ('AOA', 'CL', 'CD', 'CMZ'):
                data.at[i, column] = row.get(column, np.nan)
            finite = np.isfinite([row['AOA'], row['CL'], row['CD']]).all()
            data.at[i, 'status'] = ('target_cl_not_reached' if not reached else
                                   'valid_cd' if finite and row['CD'] > 0 else 'invalid_target_output')
            data.at[i, 'detail'] = ''
            if count % 5000 == 0:
                print(f'Operating points reselected: {count}/{int(eligible.sum())}', flush=True)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    name = f'operating_points_{stamp}.csv'
    data.to_csv(folder / name, index=False)
    # Keep the old metadata as well as the original evaluation data for reproducibility.
    (folder / f'surface_settings_before_{stamp}.json').write_text(meta_path.read_text())
    meta.update(selected_operating_points=name, cl_tolerance=cl_tolerance,
                cm_selection_target=target, cm_selection_tolerance=cm_tolerance,
                operating_points_reselected_from_saved_sweeps=True)
    temporary = folder / 'surface_settings.json.tmp'
    temporary.write_text(json.dumps(meta, indent=2) + '\n')
    temporary.replace(meta_path)
    print(f'Saved reselected operating points: {folder / name}', flush=True)


def project_to_surface(x, y, z, good, px, py):
    """Interpolate on the same two triangles per grid cell as the plotted mesh."""
    result = np.full(len(px), np.nan)
    for k, (xx, yy) in enumerate(zip(px, py)):
        if not np.isfinite([xx, yy]).all() or not (x[0] <= xx <= x[-1] and y[0] <= yy <= y[-1]):
            continue
        j = min(np.searchsorted(x, xx, side='right') - 1, len(x) - 2)
        i = min(np.searchsorted(y, yy, side='right') - 1, len(y) - 2)
        if not good[i:i+2, j:j+2].all():
            continue
        u = (xx - x[j]) / (x[j+1] - x[j])
        v = (yy - y[i]) / (y[i+1] - y[i])
        if v <= u:
            result[k] = (1-u)*z[i,j] + (u-v)*z[i,j+1] + v*z[i+1,j+1]
        else:
            result[k] = (1-v)*z[i,j] + u*z[i+1,j+1] + (v-u)*z[i+1,j]
    return result


def trajectory_rows(history, historic_best=False):
    """Return actual generation leaders, or running best under each case's ranking."""
    leaders = history.loc[pd.to_numeric(history.selection_rank).eq(1)].copy()
    paths = {}
    for case, group in leaders.groupby('case', sort=False):
        group = group.sort_values('generation')
        if group.generation.duplicated().any():
            raise ValueError('History contains multiple runs per case; select one run first')
        selected, best, best_key = [], None, None
        for _, row in group.iterrows():
            valid = (str(row.get('evaluation_valid', False)).lower() in ('true', 'yes', '1')
                     and np.isfinite(row.CD) and row.CD > 0)
            violation = float(row.get('dae11_constraint_violation', np.nan))
            if not valid:
                key = (2, np.inf, np.inf)
            elif case == 'constrained':
                key = ((0, row.CD, 0) if np.isfinite(violation) and violation <= 1
                       else (1, violation if np.isfinite(violation) else np.inf, row.CD))
            else:
                key = (0, row.CD, 0)
            if best_key is None or key < best_key:
                best, best_key = row.copy(), key
            chosen = best.copy() if historic_best else row.copy()
            chosen['source_generation'] = chosen.generation
            chosen['generation'] = row.generation
            if key[0] == 2 and not historic_best:
                chosen['CD'] = np.nan
            selected.append(chosen)
        paths[case] = pd.DataFrame(selected)
    return paths


def plot(folder, history_file=None, historic_best=False, path_every=10, prepare_only=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13,
                         'font.weight': 'bold', 'axes.labelweight': 'bold',
                         'axes.titleweight': 'bold', 'axes.linewidth': 1.1,
                         'mathtext.default': 'bf', 'pdf.fonttype': 42,
                         'ps.fonttype': 42})
    meta = json.loads((folder / 'surface_settings.json').read_text())
    pairs = [tuple(pair) for pair in meta['pairs']]
    mapping = pd.read_csv(folder / 'grid_mapping.csv')
    results = pd.read_csv(folder / meta.get('selected_operating_points',
                                          'evaluation_run/pilot_samples.csv'))
    if not np.array_equal(results.Airfoil_idx, np.arange(1, len(mapping) + 1)):
        raise ValueError('Evaluation rows do not match the grid mapping')
    data = mapping.merge(results, on='Airfoil_idx', validate='one_to_one')
    limits = dict(meta.get('constraints', CONSTRAINTS))
    # Display-only allowance; do not alter solver selection or optimization limits.
    limits['CMZ'] = (limits['CMZ'][0], .021)
    data = classify_constraints(add_geometry_metrics(folder, data), limits)
    if meta.get('center_history'):
        anchors = data.loc[data.Airfoil_idx.isin(meta['anchor_ids'])].copy()
        anchors['recorded_cd'] = meta['center_recorded_cd']
        anchors['cd_difference'] = anchors.CD - meta['center_recorded_cd']
        anchors.to_csv(folder / 'optimum_consistency_check.csv', index=False)
        print('Exact optimum checks:\n' + anchors[['pair_id', 'CD', 'cd_difference',
                                                   'within_constraints']].to_string(index=False))
    data.to_csv(folder / 'surface_results.csv', index=False)
    valid = data.status.eq('valid_cd') & np.isfinite(data.CD) & data.CD.gt(0)
    vmin, vmax = ((float(data.loc[valid, 'CD'].min()), float(data.loc[valid, 'CD'].max()))
                  if valid.any() else (0., 1.))
    if 'display_cd_range' in meta:
        vmin, vmax = meta['display_cd_range']
    if vmax == vmin:
        vmax += 1e-6
    norm = Normalize(vmin, vmax)
    style = meta.get('plot_style', {})
    cmap_name = style.get('cmap', 'bwr')
    n = meta['grid_size']
    summaries = []
    paths = trajectory_rows(pd.read_csv(history_file, low_memory=False), historic_best) if history_file else {}
    paths = {case: path for case, path in paths.items() if case == 'constrained'}
    path_colors = {'constrained': '#008000'}
    path_width = 1.5
    path_outline = [pe.Stroke(linewidth=path_width + 2, foreground='white'), pe.Normal()]
    if paths:
        pd.concat(paths.values(), ignore_index=True).to_csv(
            folder / ('trajectory_historic_best.csv' if historic_best else 'trajectory_generation_best.csv'),
            index=False)
        # Compute the historic sequence using every generation before thinning it.
        for case, path in paths.items():
            keep = path.generation.mod(path_every).eq(0)
            keep.iloc[0] = True
            keep.iloc[-1] = True
            paths[case] = path.loc[keep].copy()
    projections = {}
    failure_height = vmax + .05 * (vmax - vmin)
    bwr_handle = tuple(Patch(facecolor=c) for c in ('blue', 'white', 'red'))
    (folder / 'surface_display.json').write_text(json.dumps({
        'lift_failure_patch_height': failure_height,
        'lift_failure_patch_meaning': 'Gray categorical marker; height is NOT a CD prediction',
        'constraints': limits,
        'out_of_constraints': 'BWR curved patches with crossed 3D lines interpolated on actual CD surface',
        'constraint_boundary': 'Black 3pt interpolated normalized-violation contour; black outer rim',
        'trajectory_height': 'Projected surface CD, not actual optimizer CD; missing surface regions break path',
        'other_failures': 'Left unpainted; not classified as constraint violations',
    }, indent=2) + '\n')

    common_cd_range = (vmin, vmax)

    def panel(ax, k, mode):
        vmin, vmax = meta.get('display_cd_ranges', {}).get(str(k), common_cd_range)
        norm = Normalize(vmin, vmax)
        failure_height = vmax + .05 * (vmax - vmin)
        p, q = pairs[k]
        subset = data.loc[data.pair_id == k].sort_values(['row', 'column'])
        x = display_values(p, subset[p].to_numpy()).reshape(n, n)
        y = display_values(q, subset[q].to_numpy()).reshape(n, n)
        good = (subset.status.eq('valid_cd') & np.isfinite(subset.CD) & subset.CD.gt(0)).to_numpy().reshape(n, n)
        z = subset.CD.to_numpy().reshape(n, n)
        # Draw only complete valid cells; never bridge a failed evaluation.
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        faces, colors, failed_faces, outside_faces, outside_colors = [], [], [], [], []
        boundary_segments = []
        inside = subset.within_constraints.to_numpy().reshape(n, n)
        known = subset.constraints_known.to_numpy().reshape(n, n)
        missed = subset.status.eq('target_cl_not_reached').to_numpy().reshape(n, n)
        margins = np.maximum.reduce([
            np.abs(subset[name].to_numpy(dtype=float) - target) / tolerance - 1
            for name, (target, tolerance) in limits.items()
        ]).reshape(n, n)
        for i in range(n - 1):
            for j in range(n - 1):
                corners = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
                if all(good[a, b] for a, b in corners):
                    face = [(x[a, b], y[a, b], z[a, b]) for a, b in corners]
                    if mode == 'unconstrained':
                        faces.append(face)
                        colors.append(float(np.mean([z[a, b] for a, b in corners])))
                    elif all(known[a, b] for a, b in corners):
                        for indices in ((0, 1, 2), (0, 2, 3)):
                            vertices = np.asarray([face[t] for t in indices])
                            values = np.asarray([margins[corners[t]] for t in indices])
                            clipped = clip_constraint_polygon(vertices, values, True)
                            if len(clipped) >= 3:
                                faces.append(clipped)
                                colors.append(float(np.mean(np.asarray(clipped)[:, 2])))
                            if mode == 'combined':
                                clipped = clip_constraint_polygon(vertices, values, False)
                                if len(clipped) >= 3:
                                    outside_faces.append(clipped)
                                    outside_colors.append(float(np.mean(np.asarray(clipped)[:, 2])))
                            crossings = []
                            for t in range(3):
                                u = (t + 1) % 3
                                if (values[t] <= 0) != (values[u] <= 0):
                                    crossings.append(vertices[t] + (vertices[u] - vertices[t]) *
                                                     (-values[t] / (values[u] - values[t])))
                            if len(crossings) == 2:
                                boundary_segments.append(crossings)
                elif mode != 'constrained' and all(good[a, b] or missed[a, b] for a, b in corners):
                    failed_faces.append([(x[a, b], y[a, b], failure_height) for a, b in corners])
        mesh = Poly3DCollection(faces, cmap=cmap_name, norm=norm, edgecolors='none', rasterized=True)
        mesh.set_array(np.asarray(colors))
        ax.add_collection3d(mesh)
        if outside_faces:
            outside_mesh = Poly3DCollection(outside_faces, cmap=cmap_name, norm=norm,
                                            edgecolors='none', rasterized=True)
            shade = style.get('outside_shade', 0)
            if shade:
                rgba = plt.get_cmap(cmap_name)(norm(np.asarray(outside_colors)))
                rgba[:, :3] = (1-shade)*rgba[:, :3] + shade*np.array([.35, .35, .35])
                outside_mesh.set_facecolor(rgba)
            else:
                outside_mesh.set_array(np.asarray(outside_colors))
            ax.add_collection3d(outside_mesh)
            cross_lines = (surface_cross_lines(outside_faces, (x.min(), x.max()),
                                             (y.min(), y.max()), density=style.get('hatch_density', 14))
                           if style.get('hatch_alpha', 1) > 0 else [])
            if cross_lines:
                points = np.asarray([point for segment in cross_lines
                                     for point in [*segment, (np.nan, np.nan, np.nan)]])
                ax.plot(points[:, 0], points[:, 1], points[:, 2], color='black',
                        linewidth=.65, alpha=style.get('hatch_alpha', 1),
                        solid_capstyle='round', antialiased=True, zorder=15)
        # Outline only evaluated outer edges; never bridge missing CD values.
        outer = ([(0, j) for j in range(n)] + [(i, n - 1) for i in range(1, n)] +
                 [(n - 1, j) for j in range(n - 2, -1, -1)] +
                 [(i, 0) for i in range(n - 2, -1, -1)])
        for a, b in zip(outer[:-1], outer[1:]):
            if good[a] and good[b]:
                edge = np.asarray([(x[a], y[a], z[a]), (x[b], y[b], z[b])])
                if mode == 'constrained':
                    if not (known[a] and known[b]):
                        continue
                    ma, mb = margins[a], margins[b]
                    if ma > 0 and mb > 0:
                        continue
                    if (ma <= 0) != (mb <= 0):
                        crossing = edge[0] + (edge[1] - edge[0]) * (-ma / (mb - ma))
                        edge[0 if ma > 0 else 1] = crossing
                if len(edge) >= 2:
                    boundary_segments.append([edge[0], edge[-1]])
        if boundary_segments:
            line = np.asarray([point for segment in boundary_segments
                               for point in [*segment, (np.nan, np.nan, np.nan)]])
            ax.plot(line[:, 0], line[:, 1], line[:, 2], color='black',
                    linewidth=style.get('boundary_width', 3.0),
                    solid_capstyle='round', solid_joinstyle='round', antialiased=True, zorder=20)
        if failed_faces:
            ax.add_collection3d(Poly3DCollection(failed_faces, facecolors='#999999',
                                                edgecolors='none', alpha=.75))
        if meta.get('center_history'):
            anchor = subset.loc[subset.Airfoil_idx.isin(meta['anchor_ids'])]
            if len(anchor) == 1 and anchor.iloc[0].status == 'valid_cd':
                row = anchor.iloc[0]
                if mode != 'constrained' or row.within_constraints:
                    ax.plot([display_values(p, row[p])], [display_values(q, row[q])],
                            [row.CD], marker='*', markersize=style.get('star_size', 10),
                            color=style.get('star_color', 'black'),
                            markeredgecolor=style.get('star_edge', 'black'),
                            markeredgewidth=1.3, zorder=35)
        for case, path in paths.items():
            px = display_values(p, path[p].to_numpy())
            py = display_values(q, path[q].to_numpy())
            pz = project_to_surface(x[0], y[:, 0], z, good, px, py)
            # Keep the same full-surface projection in every display mode.
            projected = path[['case', 'generation', 'source_generation', 'CD']].copy()
            projected = projected.rename(columns={'CD': 'actual_cd'})
            projected['pair'] = f'{p}__{q}'
            projected['view'] = mode
            projected['projected_cd'] = pz
            projections[(mode, k, case)] = projected
            color = path_colors.get(case, '#222222')
            ax.plot(px, py, pz, color=color, linewidth=path_width, marker='o',
                    markersize=3, markeredgecolor='white', markeredgewidth=.7,
                    path_effects=path_outline, zorder=30)
            if len(pz):
                for index, marker in ((0, 's'), (len(pz) - 1, '*')):
                    if not np.isfinite(pz[index]):
                        continue
                    ax.plot([px[index]], [py[index]], [pz[index]], color=color,
                            marker=marker, markersize=7 if marker == 's' else 10, markeredgecolor='white',
                            markeredgewidth=1, zorder=31)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(y.min(), y.max())
        ax.set_zlim(vmin, failure_height + .03 * (vmax - vmin))
        ax.set_xlabel(LABELS[p], labelpad=style.get('label_pad', 12))
        ax.set_ylabel(LABELS[q], labelpad=style.get('label_pad', 12))
        ax.set_zlabel(r'$C_D$', labelpad=style.get('label_pad', 9))
        if style.get('horizontal_labels', False):
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_rotate_label(False)
                axis.label.set_rotation(0)
                axis.label.set_fontsize(style.get('font_size', 16))
                axis.label.set_fontweight('bold')
        ax.view_init(elev=27, azim=-130)
        ax.set_box_aspect((1.15, 1.15, .8))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
            formatter = ScalarFormatter(useOffset=False)
            formatter.set_scientific(False)
            axis.set_major_formatter(formatter)
            axis.pane.fill = False
            axis._axinfo['grid'].update(color=(.85, .85, .85, 1), linewidth=.6)
        ax.tick_params(labelsize=style.get('tick_size', style.get('font_size', 10)),
                       pad=style.get('tick_pad', 2))
        ax.tick_params(axis='z', pad=style.get('z_tick_pad', 6))
        for label in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
            label.set_fontweight('bold')
        return mesh

    if prepare_only:
        return panel

    for k in range(len(pairs)):
        subset = data.loc[data.pair_id == k]
        good = subset.loc[subset.status.eq('valid_cd') & np.isfinite(subset.CD) & subset.CD.gt(0)]
        summaries.append({'pair': ' + '.join(pairs[k]), 'n_points': len(subset),
                          'n_valid': len(good), 'cd_min': good.CD.min(),
                          'n_within_constraints': int(subset.within_constraints.sum()),
                          'within_fraction_of_all': float(subset.within_constraints.mean()),
                          'within_fraction_of_valid_cd': (float(good.within_constraints.mean()) if len(good) else np.nan),
                          'cd_max': good.CD.max(),
                          'n_target_not_reached': int(subset.status.eq('target_cl_not_reached').sum()),
                          'n_invalid_geometry': int(subset.status.isin(['geometry_invalid', 'decode_failed']).sum())})
        for name in limits:
            summaries[-1][f'n_valid_cd_failing_{name}'] = int((~good[f'{name}_within_constraints']).sum())
    for mode in ('unconstrained', 'constrained', 'combined'):
        destination = folder / mode
        destination.mkdir(exist_ok=True)
        handles = [bwr_handle]
        labels = ['CD at target CL' if mode == 'unconstrained' else 'Within constraints']
        if mode == 'combined':
            handles.append(tuple(Patch(facecolor=c, edgecolor='black', linewidth=0,
                                       hatch='xx') for c in ('blue', 'white', 'red')))
            labels.append('Out-of-constraints')
        if mode != 'constrained' and data.status.eq('target_cl_not_reached').any():
            handles.append(Patch(facecolor='#999999'))
            labels.append('Target CL not reached')
        for case in paths:
            handles.append(Line2D([], [], color=path_colors.get(case, '#222222'),
                                  linewidth=path_width, path_effects=path_outline))
            labels.append(f'{case.capitalize()} path')
        selections = [list(range(len(pairs)))]
        if len(pairs) > 1:
            selections += [[k] for k in range(len(pairs))]
        for selection in selections:
            combined = len(selection) > 1
            fig = plt.figure(figsize=(8 * len(pairs), 8) if combined else (10, 8))
            fig.subplots_adjust(left=.055 if combined else .025,
                                right=.88 if combined else .85, bottom=.09, top=.99,
                                wspace=.07, hspace=.04)
            for slot, k in enumerate(selection, 1):
                ax = fig.add_subplot(1, len(pairs), slot, projection='3d') if combined else fig.add_subplot(111, projection='3d')
                mesh = panel(ax, k, mode)
            if valid.any():
                fig.colorbar(mesh, cax=fig.add_axes([.91, .30, .018, .45]), label=r'$C_D$')
            fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
                       loc='lower center', ncol=min(3, len(handles)), frameon=False, fontsize=13)
            stem = 'parsec_surfaces' if combined else '__'.join(pairs[selection[0]])
            if paths:
                stem += '_path_historic' if historic_best else '_path_generation'
            for ext in ('png', 'pdf'):
                fig.savefig(destination / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
            plt.close(fig)
    pd.DataFrame(summaries).to_csv(folder / 'surface_summary.csv', index=False)
    if projections:
        pd.concat(projections.values(), ignore_index=True).to_csv(
            folder / ('trajectory_projection_historic.csv' if historic_best
                      else 'trajectory_projection_generation.csv'), index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f'Saved figures and results: {folder}')
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, help='Existing sensitivity folder; latest by default')
    parser.add_argument('--grid-size', type=int, default=194)
    parser.add_argument('--cl-tolerance', type=float, default=.02,
                        help='CL envelope half-width for closest-CM operating-point selection')
    parser.add_argument('--bounds-scale', type=float, default=5,
                        help='Absolute multiplier of original pilot half-widths (e.g. 15), capped at repository bounds')
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default=os.environ.get('RAIFOIL_BACKEND', 'cpu'))
    parser.add_argument('--plot-only', type=Path)
    parser.add_argument('--reselect-operating-points', action='store_true',
                        help='With --plot-only, reselect CL/CM from saved raw sweeps, without rAIFoil')
    parser.add_argument('--history', type=Path, help='Combined trajectory study history.csv')
    parser.add_argument('--center-history', type=Path,
                        help='Fix other genes at constrained path endpoint; --historic-best also controls center selection')
    parser.add_argument('--allow-source-change', action='store_true',
                        help='Explicitly allow code hashes differing from source sensitivity study')
    parser.add_argument('--historic-best', action='store_true',
                        help='Use running best under case ranking for both trajectory and history-based slice center')
    parser.add_argument('--path-every', type=int, default=10,
                        help='Show every Nth generation, always including first and last')
    args = parser.parse_args()
    import matplotlib  # Check dependency before solver work.
    if args.path_every < 1:
        parser.error('--path-every must be positive')
    if not np.isfinite(args.cl_tolerance) or args.cl_tolerance < 0:
        parser.error('--cl-tolerance must be finite and nonnegative')
    if args.reselect_operating_points and not args.plot_only:
        parser.error('--reselect-operating-points requires --plot-only')
    if args.center_history and args.plot_only:
        parser.error('Changing the slice center requires new evaluations, not --plot-only')
    if args.plot_only:
        if args.reselect_operating_points:
            reselect_operating_points(args.plot_only.resolve(), args.cl_tolerance)
        plot(args.plot_only.resolve(), args.history, args.historic_best, args.path_every)
        return
    if args.grid_size < 3:
        parser.error('--grid-size must be >=3')
    if not np.isfinite(args.cl_tolerance) or args.cl_tolerance < 0:
        parser.error('--cl-tolerance must be finite and nonnegative')
    if args.bounds_scale is not None and (not np.isfinite(args.bounds_scale) or args.bounds_scale <= 0):
        parser.error('--bounds-scale must be finite and positive')
    study = args.study.resolve() if args.study else max(
        (p for p in (ROOT / 'studies').glob('parsec_sensitivity_*') if (p / 'settings.json').is_file()),
        key=lambda p: p.stat().st_mtime)
    settings = json.loads((study / 'settings.json').read_text())
    bounds = pd.read_csv(study / 'bounds.csv')
    if args.bounds_scale is not None:
        bounds = scaled_bounds(bounds, args.bounds_scale)
    bounds_source = str(study / 'bounds.csv')
    if args.center_history:
        parent = args.center_history.resolve().parent
        candidates = [parent / 'bounds.csv', parent.parent / 'bounds.csv']
        trajectory_bounds = next((p for p in candidates if p.is_file()), None)
        if trajectory_bounds is None:
            raise ValueError('Cannot find trajectory bounds.csv beside history or in its parent')
        saved = pd.read_csv(trajectory_bounds)
        if saved.parameter.tolist() != bounds.parameter.tolist():
            raise ValueError('Trajectory parameter order differs from surface study')
        if (not np.isfinite(saved[['lower', 'upper']].to_numpy()).all()
                or (saved.lower > saved.upper).any()):
            raise ValueError('Invalid trajectory bounds snapshot')
        bounds = saved
        bounds_source = str(trajectory_bounds)
        print(f'Using actual trajectory bounds: {trajectory_bounds}', flush=True)
    for name in ('parameterizations/parsec.py', 'core/fitness.py', 'core/evaluation.py'):
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != settings['source_sha256'][name]:
            if not args.allow_source_change:
                raise RuntimeError(f'{name} changed since sensitivity run; review changes then use --allow-source-change')
            print(f'WARNING: using changed source: {name}', flush=True)
    with Path(settings['inverse']).open(newline='', encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if r['method'].lower() == 'parsec']
    if len(rows) != 1 or rows[0] != settings['inverse_row']:
        raise RuntimeError('Inverse reference changed since sensitivity study')
    if ((bounds.reference < bounds.lower - 1e-12) | (bounds.reference > bounds.upper + 1e-12)).any():
        raise ValueError('Reference lies outside saved bounds')
    names = bounds.parameter.tolist()
    center = bounds.reference.to_numpy()
    center_row = None
    rounding_adjustments = []
    if args.center_history:
        history = pd.read_csv(args.center_history, low_memory=False)
        history = history.loc[history['case'].eq('constrained') & history.selection_rank.eq(1)]
        if history.empty or history.generation.duplicated().any():
            raise ValueError('Expected one constrained leader per generation')
        # Use precisely the same selection routine as the displayed path endpoint.
        endpoint = trajectory_rows(history, args.historic_best)['constrained'].iloc[-1]
        center_row = history.loc[history.generation.eq(endpoint.source_generation)].iloc[0]
        print(f'Slice center: {"historic best" if args.historic_best else "final generation best"}, '
              f'generation {int(center_row.generation)}, CD={center_row.CD:.10g}', flush=True)
        if (str(center_row.evaluation_valid).lower() not in ('true', 'yes', '1')
                or not np.isfinite(center_row.CD) or center_row.CD <= 0):
            raise ValueError('Selected constrained center has no valid evaluation')
        for column, (target, tolerance) in CONSTRAINTS.items():
            field = 'dae11_cm' if column == 'CMZ' else f'dae11_{column}'
            if not np.isfinite(center_row[field]) or abs(center_row[field] - target) > tolerance + 1e-12:
                raise ValueError(f'Selected constrained center fails {column}')
        center = center_row[names].to_numpy(dtype=float)
        bounds, rounding_adjustments = include_rounded_center(bounds, center)
        for adjustment in rounding_adjustments:
            print(f'Including serialized optimum: {adjustment}', flush=True)
    n = args.grid_size
    samples, mapping, anchor_ids = [], [], []
    for k, (p, q) in enumerate(PAIRS):
        a, b = names.index(p), names.index(q)
        if bounds.upper.iloc[a] <= bounds.lower.iloc[a] or bounds.upper.iloc[b] <= bounds.lower.iloc[b]:
            raise ValueError(f'Cannot vary a fixed parameter: {p}, {q}')
        x = axis_with_anchor(bounds.lower.iloc[a], bounds.upper.iloc[a], n, center[a]) if center_row is not None else np.linspace(bounds.lower.iloc[a], bounds.upper.iloc[a], n)
        y = axis_with_anchor(bounds.lower.iloc[b], bounds.upper.iloc[b], n, center[b]) if center_row is not None else np.linspace(bounds.lower.iloc[b], bounds.upper.iloc[b], n)
        for i, yy in enumerate(y):
            for j, xx in enumerate(x):
                row = center.copy()
                row[a], row[b] = xx, yy
                samples.append(row)
                mapping.append({'Airfoil_idx': len(samples), 'pair_id': k, 'row': i, 'column': j})
                if center_row is not None and xx == center[a] and yy == center[b]:
                    anchor_ids.append(len(samples))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = ROOT / 'studies' / f'parsec_surfaces_{stamp}'
    output.mkdir(exist_ok=False)
    bounds.to_csv(output / 'bounds.csv', index=False)
    pd.DataFrame(samples, columns=names).to_csv(output / 'sample_parameters.csv', index=False)
    pd.DataFrame(mapping).to_csv(output / 'grid_mapping.csv', index=False)
    (output / 'surface_settings.json').write_text(json.dumps({
        'source_study': str(study), 'grid_size': n, 'pairs': PAIRS,
        'center_history': str(args.center_history.resolve()) if args.center_history else None,
        'center_generation': int(center_row.generation) if center_row is not None else None,
        'center_selection': ('historic_best' if args.historic_best else 'final_generation_best') if center_row is not None else 'reference',
        'center_recorded_cd': float(center_row.CD) if center_row is not None else None,
        'anchor_ids': anchor_ids,
        'bounds_source': bounds_source,
        'bounds_rounding_adjustments': rounding_adjustments,
        'allow_source_change': args.allow_source_change,
        'constraints': CONSTRAINTS,
        'cl_target': settings['cl_target'], 'cl_tolerance': args.cl_tolerance,
        'cm_selection_target': CONSTRAINTS['CMZ'][0],
        'cm_selection_tolerance': CONSTRAINTS['CMZ'][1],
        'bounds_scale': args.bounds_scale if args.bounds_scale is not None else settings.get('bounds_scale'),
        'bounds_policy': 'Original pilot half-widths times scale, capped at saved repository bounds',
        'no_go_definition': 'Target CL not reached in saved AoA sweep; not proof of unattainability at all AoAs',
        'constraint_application': 'Select closest CM within CL envelope, then apply identical masks to all views',
        'fixed_genotype': dict(zip(names, center)), 'operating_settings': settings,
        'interpretation': 'Direct conditional slices at saved fixed_genotype; not marginal effects or Sobol indices',
    }, indent=2) + '\n')
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(('PARSEC_', 'GEOM_INTERSECTION_', 'DRELA_DAE11_', 'CL_TARGET_', 'PARAM_REFERENCE_')):
            env.pop(key)
    env.update(settings['environment'])
    for key, value in [('CASE_AOA_MIN', 'aoa_min'), ('CASE_AOA_MAX', 'aoa_max'),
                       ('CASE_AOA_N_POINTS', 'aoa_n_points'), ('CASE_MACH', 'mach'),
                       ('CASE_RE', 'reynolds'), ('CASE_CL_TARGET', 'cl_target')]:
        env[key] = str(settings[value])
    print(f'{len(samples)} geometry evaluations; output: {output}', flush=True)
    print('Actual limits (repository caps retained):\n' +
          bounds[['parameter', 'lower', 'upper']].to_string(index=False), flush=True)
    subprocess.run([sys.executable, str(ROOT / 'studies/parsec_validity_pilot.py'),
                    '--samples', str(len(samples)), '--backend', args.backend,
                    '--cl-tolerance', str(args.cl_tolerance),
                    '--cm-target', str(CONSTRAINTS['CMZ'][0]),
                    '--cm-tolerance', str(CONSTRAINTS['CMZ'][1]),
                    '--bounds-scale', str(args.bounds_scale if args.bounds_scale is not None
                                          else settings.get('bounds_scale', 1)),
                    '--bounds-file', str(output / 'bounds.csv'),
                    '--sample-file', str(output / 'sample_parameters.csv'),
                    '--inverse', settings['inverse'], '--output', str(output / 'evaluation_run')],
                   cwd=ROOT, env=env, check=True)
    plot(output, args.history, args.historic_best, args.path_every)


if __name__ == '__main__':
    main()
