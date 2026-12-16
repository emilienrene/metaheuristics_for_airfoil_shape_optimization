"""Historic-best conditional surfaces and filled contours at ten iterations."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from parsec_pair_surfaces import (
    ROOT, LABELS, axis_with_anchor, display_values, include_rounded_center,
    plot, trajectory_rows,
)

SNAPSHOTS = [0, 3, 8, 16, 28, 45, 70, 100, 155, 231]
PAIRS = [('X_UP', 'Z_UP'), ('X_UP', 'alpha_TE'), ('Z_UP', 'alpha_TE')]
# Scale typography relative to the convergence figure width.
PAPER_SCALE = 36 / 11.5
TEXT_SIZE = 13 * PAPER_SCALE
TICK_SIZE = 10 * PAPER_SCALE
PLOT_STYLE = {'cmap': 'RdYlGn_r', 'outside_shade': .30, 'hatch_density': 7,
              'hatch_alpha': 0, 'boundary_width': 1.4 * PAPER_SCALE,
              'star_size': 28, 'star_color': 'white',
              'star_edge': 'black', 'font_size': TEXT_SIZE, 'tick_size': TICK_SIZE,
              'label_pad': 13, 'tick_pad': 2.5, 'z_tick_pad': 5,
              'horizontal_labels': True}
CONTOUR_LEVELS = 15


def make_grid(bounds, center, n):
    names = bounds.parameter.tolist()
    samples, mappings, anchors = [], [], []
    for k, (p, q) in enumerate(PAIRS):
        a, b = names.index(p), names.index(q)
        x = axis_with_anchor(bounds.lower.iloc[a], bounds.upper.iloc[a], n, center[a])
        y = axis_with_anchor(bounds.lower.iloc[b], bounds.upper.iloc[b], n, center[b])
        xx, yy = np.meshgrid(x, y)
        block = np.tile(center, (n*n, 1))
        block[:, a], block[:, b] = xx.ravel(), yy.ravel()
        offset = k*n*n
        samples.append(block)
        mappings.append(pd.DataFrame({'Airfoil_idx': np.arange(offset+1, offset+n*n+1),
                         'pair_id': k, 'row': np.repeat(np.arange(n), n),
                         'column': np.tile(np.arange(n), n)}))
        found = np.flatnonzero((xx.ravel() == center[a]) & (yy.ravel() == center[b]))
        if len(found) != 1:
            raise ValueError('Expected exactly one historic-best anchor per pair')
        anchors.append(int(offset + found[0] + 1))
    return pd.DataFrame(np.vstack(samples), columns=names), pd.concat(mappings), anchors


def contour_panel(ax, data, meta, pair_id, norm):
    import matplotlib.tri as tri
    from matplotlib.ticker import MaxNLocator
    p, q = meta['pairs'][pair_id]
    g = data.loc[data.pair_id.eq(pair_id)].sort_values(['row', 'column'])
    n = meta['grid_size']
    x, y = display_values(p, g[p].to_numpy()), display_values(q, g[q].to_numpy())
    z = g.CD.to_numpy(float)
    limits = dict(meta['constraints'])
    limits['CMZ'] = (limits['CMZ'][0], .021)
    margin = np.maximum.reduce([np.abs(g[key].to_numpy(float)-target)/tol-1
                                for key, (target, tol) in limits.items()])
    good = g.status.eq('valid_cd').to_numpy() & np.isfinite(z) & (z > 0) & np.isfinite(margin)
    triangles = []
    for i in range(n-1):
        for j in range(n-1):
            a = i*n+j
            # Match the 3D renderer: only fully evaluated quadrilateral cells.
            if good[[a, a+1, a+n, a+n+1]].all():
                triangles.extend([[a, a+1, a+n+1], [a, a+n+1, a+n]])
    if triangles:
        mesh = tri.Triangulation(x, y, triangles=np.asarray(triangles))
        levels = np.linspace(norm.vmin, norm.vmax, CONTOUR_LEVELS)
        ax.tricontourf(mesh, np.nan_to_num(z), levels=levels,
                       cmap=PLOT_STYLE['cmap'], norm=norm)
        ax.tricontour(mesh, np.nan_to_num(z), levels=levels[1:-1],
                      colors='black', linewidths=.45, alpha=.5)
        values = margin[np.unique(triangles)]
        if values.min() < 0 < values.max():
            ax.tricontour(mesh, np.nan_to_num(margin), levels=[0], colors='black',
                          linewidths=PLOT_STYLE['boundary_width'])
        if values.max() > 0:
            ax.tricontourf(mesh, np.nan_to_num(margin),
                           levels=[0, max(1., values.max()+1)],
                           colors=[(.35, .35, .35, PLOT_STYLE['outside_shade'])])
    missed = g.status.eq('target_cl_not_reached').to_numpy().reshape(n, n)
    if missed.any():
        ax.contourf(x.reshape(n, n), y.reshape(n, n), missed.astype(float),
                    levels=[.5, 1.5], colors=['#999999'])
    anchor = g.loc[g.Airfoil_idx.isin(meta['anchor_ids'])].iloc[0]
    if anchor.status == 'valid_cd':
        ax.plot(display_values(p, anchor[p]), display_values(q, anchor[q]),
                marker='*', markersize=PLOT_STYLE['star_size'], color=PLOT_STYLE['star_color'],
                markeredgecolor=PLOT_STYLE['star_edge'], markeredgewidth=1.3, zorder=20)
    ax.set(xlim=(x.min(), x.max()), ylim=(y.min(), y.max()), xlabel=LABELS[p], ylabel=LABELS[q])
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(False, which='both')
    ax.tick_params(direction='in', length=4 * PAPER_SCALE, width=1.2 * PAPER_SCALE)
    ax.set_ylabel(LABELS[q], rotation=0, labelpad=75, fontsize=TEXT_SIZE, fontweight='bold')
    ax.set_xlabel(LABELS[p], fontsize=TEXT_SIZE, fontweight='bold', labelpad=8)
    ax.tick_params(labelsize=TICK_SIZE)
    for spine in ax.spines.values():
        spine.set_linewidth(1.25 * PAPER_SCALE)


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    index = pd.read_csv(root / 'snapshots.csv').sort_values('generation')
    if index.generation.tolist() != SNAPSHOTS:
        raise ValueError('Expected all ten requested snapshots before plotting')
    folders = [root / name for name in index.folder]
    ranges, missed = {str(k): [] for k in range(len(PAIRS))}, False
    for folder in folders:
        d = pd.read_csv(folder / 'evaluation_run/pilot_samples.csv')
        mapping = pd.read_csv(folder / 'grid_mapping.csv')[['Airfoil_idx', 'pair_id']]
        d = mapping.merge(d, on='Airfoil_idx', validate='one_to_one')
        for k, group in d.groupby('pair_id'):
            cd = group.loc[group.status.eq('valid_cd') & np.isfinite(group.CD) & group.CD.gt(0), 'CD']
            if len(cd):
                ranges[str(k)].extend([float(cd.min()), float(cd.max())])
        missed |= d.status.eq('target_cl_not_reached').any()
    pair_ranges = {}
    for k, values in ranges.items():
        if not values:
            raise ValueError(f'No valid CD predictions for pair {k}')
        lo, hi = min(values), max(values)
        pair_ranges[k] = [lo, hi if hi > lo else lo+1e-6]
    panels, tables, metadata = [], [], []
    for folder in folders:
        path = folder / 'surface_settings.json'
        meta = json.loads(path.read_text())
        meta.pop('display_cd_range', None)
        meta['display_cd_ranges'] = pair_ranges
        meta['plot_style'] = PLOT_STYLE
        path.write_text(json.dumps(meta, indent=2)+'\n')
        panels.append(plot(folder, prepare_only=True))
        tables.append(pd.read_csv(folder / 'surface_results.csv', low_memory=False))
        metadata.append(meta)
    plt.rcParams.update({'font.family': 'DejaVu Sans',
                         'text.usetex': False,
                         'mathtext.fontset': 'dejavusans', 'mathtext.default': 'bf',
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'font.size': TEXT_SIZE, 'font.weight': 'bold',
                         'axes.labelsize': TEXT_SIZE, 'axes.labelweight': 'bold',
                         'xtick.labelsize': TICK_SIZE, 'ytick.labelsize': TICK_SIZE})
    handles = [Patch(facecolor='white', edgecolor='black', linewidth=1.25 * PAPER_SCALE),
               Patch(facecolor=(.35, .35, .35, PLOT_STYLE['outside_shade']),
                     edgecolor='black', linewidth=1.25 * PAPER_SCALE),
               Line2D([], [], linestyle='none', marker='*', markersize=PLOT_STYLE['star_size'],
                      color=PLOT_STYLE['star_color'], markeredgecolor=PLOT_STYLE['star_edge'], markeredgewidth=1.3)]
    labels = ['Feasible', 'Infeasible', 'Historic best']
    if missed:
        handles.append(Patch(facecolor='#999999'))
        labels.append('Target CL not reached')
    for kind in ('combined_surfaces', 'combined_isocontours'):
        destination = root / kind
        destination.mkdir(exist_ok=True)
        for k, pair in enumerate(PAIRS):
            norm = Normalize(*pair_ranges[str(k)])
            is3d = kind == 'combined_surfaces'
            fig = plt.figure(figsize=(36, 15))
            fig.subplots_adjust(left=.08, right=.95 if is3d else .86,
                                bottom=.24, top=.94, wspace=.20, hspace=.25)
            for slot, generation in enumerate(index.generation):
                ax = fig.add_subplot(2, 5, slot+1, projection='3d' if is3d else None)
                if is3d:
                    panels[slot](ax, k, 'combined')
                else:
                    contour_panel(ax, tables[slot], metadata[slot], k, norm)
                from matplotlib.ticker import AutoMinorLocator, FixedLocator, NullFormatter
                axes = [ax.xaxis, ax.yaxis] + ([ax.zaxis] if is3d else [])
                for axis in axes:
                    axis.set_minor_locator(AutoMinorLocator(2))
                    axis.set_minor_formatter(NullFormatter())
                    if axis in (ax.xaxis, ax.yaxis):
                        lo, hi = sorted(axis.get_view_interval())
                        ticks = axis.get_minorticklocs()
                        ticks = ticks[(ticks > lo) & (ticks < hi)]
                        axis.set_minor_locator(FixedLocator(ticks[1:]))
                ax.tick_params(which='minor', direction='in',
                               length=2.5 * PAPER_SCALE, width=.7 * PAPER_SCALE,
                               color='black')
                ax.grid(False, which='both')
                if is3d:
                    ax.tick_params(which='major', width=1.2 * PAPER_SCALE, length=4 * PAPER_SCALE)
                    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                        axis.line.set_linewidth(1.25 * PAPER_SCALE)
                # Outer labels only; retain major and minor ticks on every panel.
                if slot < 5:
                    ax.set_xlabel('')
                    ax.xaxis.set_major_formatter(NullFormatter())
                if slot % 5:
                    ax.set_ylabel('')
                    ax.yaxis.set_major_formatter(NullFormatter())
                    if is3d:
                        ax.set_zlabel('')
                        ax.zaxis.set_major_formatter(NullFormatter())
                ax.set_title(f'Iteration {int(generation)}', fontsize=TEXT_SIZE, fontweight='bold', pad=10)
                tick_labels = ax.get_xticklabels() + ax.get_yticklabels()
                if is3d:
                    tick_labels += ax.get_zticklabels()
                for label in tick_labels:
                    label.set_fontweight('normal')
                    label.set_fontsize(TICK_SIZE)
                    label.set_rotation(0)
            if not is3d:
                from matplotlib.ticker import FormatStrFormatter, MaxNLocator
                panel_right = max(panel.get_position().x1 for panel in fig.axes)
                cax = fig.add_axes([panel_right + .02, .28, .012, .46])
                bar = fig.colorbar(ScalarMappable(norm=norm, cmap=PLOT_STYLE['cmap']),
                                   cax=cax, drawedges=False)
                bar.outline.set_linewidth(1.4 * PAPER_SCALE)
                bar.locator = MaxNLocator(nbins=5)
                bar.formatter = FormatStrFormatter('%.3f')
                bar.update_ticks()
                cax.tick_params(labelsize=TEXT_SIZE, pad=5,
                                length=3.5 * PAPER_SCALE, width=1.4 * PAPER_SCALE)
                cax.set_xlabel(r'$C_D$', fontsize=TEXT_SIZE, fontweight='bold', labelpad=12)
                for label in cax.get_yticklabels():
                    label.set_fontweight('bold')
                    label.set_rotation(0)
            fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .035),
                       ncol=len(labels), frameon=False, fontsize=TEXT_SIZE,
                       handlelength=2, columnspacing=1.5)
            for ext in ('png', 'pdf'):
                fig.savefig(destination / ('__'.join(pair)+'.'+ext), dpi=300, bbox_inches='tight')
            plt.close(fig)
    print(f'Saved combined surfaces and filled contours: {root}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'studies/parsec_evolution_inputs')
    parser.add_argument('--grid-size', type=int, default=125)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default=os.environ.get('RAIFOIL_BACKEND', 'cpu'))
    parser.add_argument('--plot-only', type=Path)
    args = parser.parse_args()
    if args.plot_only:
        render(args.plot_only.resolve())
        return
    if args.grid_size < 3:
        parser.error('--grid-size must be >= 3')
    source = args.inputs.resolve()
    meta = json.loads((source / 'surface_settings.json').read_text())
    settings = meta['operating_settings']
    history = pd.read_csv(source / 'history.csv', low_memory=False)
    leaders = trajectory_rows(history, historic_best=True)['constrained']
    missing = sorted(set(SNAPSHOTS)-set(leaders.generation))
    if missing:
        raise ValueError(f'Missing iterations: {missing}')
    chosen = leaders.set_index('generation', drop=False).loc[SNAPSHOTS].copy()
    bounds = pd.read_csv(source / 'bounds.csv')
    names = bounds.parameter.tolist()
    for _, row in chosen.iterrows():
        bounds, _ = include_rounded_center(bounds, row[names].to_numpy(dtype=float))
    inverse = Path(settings['inverse'])
    if not inverse.is_file():
        raise FileNotFoundError(inverse)
    with inverse.open(encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if r['method'].lower() == 'parsec']
    if rows != [settings['inverse_row']]:
        raise ValueError('Inverse reference changed since saved study')
    root = ROOT / 'studies' / ('parsec_surface_evolution_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    root.mkdir()
    history.to_csv(root / 'history.csv', index=False)
    chosen.to_csv(root / 'selected_history.csv', index=False)
    bounds.to_csv(root / 'bounds.csv', index=False)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(('PARSEC_', 'GEOM_INTERSECTION_', 'DRELA_DAE11_', 'CL_TARGET_', 'CM_SELECTION_', 'PARAM_REFERENCE_')):
            env.pop(key)
    env.update(settings['environment'])
    for key, field in [('CASE_AOA_MIN', 'aoa_min'), ('CASE_AOA_MAX', 'aoa_max'),
                       ('CASE_AOA_N_POINTS', 'aoa_n_points'), ('CASE_MACH', 'mach'),
                       ('CASE_RE', 'reynolds'), ('CASE_CL_TARGET', 'cl_target')]:
        env[key] = str(settings[field])
    n, records = args.grid_size, []
    print(f'Output: {root}\nEvaluations: {10*len(PAIRS)*n*n}', flush=True)
    for _, row in chosen.iterrows():
        generation = int(row.generation)
        folder = root / f'generation_{generation:04d}'
        folder.mkdir()
        center = row[names].to_numpy(dtype=float)
        samples, mapping, anchors = make_grid(bounds, center, n)
        samples.to_csv(folder / 'sample_parameters.csv', index=False)
        mapping.to_csv(folder / 'grid_mapping.csv', index=False)
        bounds.to_csv(folder / 'bounds.csv', index=False)
        snapshot = dict(meta)
        for key in ('selected_operating_points', 'display_cd_range'):
            snapshot.pop(key, None)
        snapshot.update(grid_size=n, pairs=PAIRS, center_history=str(root / 'history.csv'),
                        anchor_ids=anchors, center_generation=int(row.source_generation),
                        snapshot_generation=generation, fixed_genotype=dict(zip(names, center)),
                        center_selection='historic_best', center_recorded_cd=float(row.CD), source_study=str(source))
        (folder / 'surface_settings.json').write_text(json.dumps(snapshot, indent=2)+'\n')
        records.append({'generation': generation, 'source_generation': int(row.source_generation), 'folder': folder.name})
        pd.DataFrame(records).to_csv(root / 'snapshots.csv', index=False)
        print(f'Iteration {generation}: historic best from {int(row.source_generation)}', flush=True)
        subprocess.run([sys.executable, str(ROOT / 'studies/parsec_validity_pilot.py'),
                        '--samples', str(len(samples)), '--backend', args.backend,
                        '--cl-tolerance', str(meta['cl_tolerance']),
                        '--cm-target', str(meta['constraints']['CMZ'][0]),
                        '--cm-tolerance', str(meta['constraints']['CMZ'][1]),
                        '--bounds-file', str(folder / 'bounds.csv'),
                        '--sample-file', str(folder / 'sample_parameters.csv'),
                        '--inverse', str(inverse), '--output', str(folder / 'evaluation_run')],
                       cwd=ROOT, env=env, check=True)
    render(root)


if __name__ == '__main__':
    main()
