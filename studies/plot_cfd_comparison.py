"""Standalone portable rAIFoil/CFD filled-contour comparison at matched AoA."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_results(root, n):
    meta = json.loads((root / 'metadata.json').read_text())
    grid = pd.read_csv(root / meta['paths']['grid'])
    aero = pd.read_csv(root / meta['paths']['raifoil'])
    cfd = pd.read_csv(root / meta['paths']['cfd'])
    for name, table in [('grid', grid), ('rAIFoil', aero), ('CFD', cfd)]:
        if table.case_id.isna().any() or table.case_id.duplicated().any():
            raise ValueError(f'{name}: missing or duplicate case IDs')
        if not set(table.case_id).issubset(set(grid.case_id)):
            raise ValueError(f'{name}: unknown case IDs')
    required = ['case_id', 'status', 'aoa_deg', 'mach', 'reynolds_chord', 'CL', 'CD', 'CMZ']
    data = grid.loc[grid.grid_size.eq(n)].copy()
    if len(data) != n*n or data[['row', 'column']].duplicated().any():
        raise ValueError(f'Expected complete {n}x{n} grid mapping')
    data = data.merge(aero[required].add_suffix('_r').rename(columns={'case_id_r': 'case_id'}),
                      on='case_id', how='left', validate='one_to_one')
    data = data.merge(cfd[required].add_suffix('_c').rename(columns={'case_id_c': 'case_id'}),
                      on='case_id', how='left', validate='one_to_one').sort_values(['row', 'column'])
    ready = data.status_c.fillna('').str.lower().eq('ok')
    for field in ['aoa_deg', 'mach', 'reynolds_chord', 'CL', 'CD']:
        data[field+'_c'] = pd.to_numeric(data[field+'_c'], errors='coerce')
        if not np.isfinite(data.loc[ready, field+'_c']).all():
            raise ValueError(f'CFD rows marked ok require finite {field}')
    for field, tolerance in [('aoa_deg', 1e-5), ('mach', 1e-8), ('reynolds_chord', 1.)]:
        same = np.isclose(data[field+'_r'], data[field+'_c'], rtol=0, atol=tolerance)
        if (ready & ~same).any():
            bad = data.loc[ready & ~same, 'case_id'].tolist()
            raise ValueError(f'CFD {field} differs from requested conditions for IDs {bad[:10]}')
    good_r = data.status_r.eq('valid_cd') & np.isfinite(data.CD_r) & data.CD_r.gt(0)
    if (ready & (~good_r | ~data.CD_c.gt(0))).any():
        raise ValueError('CFD ok rows require an exported valid rAIFoil case and positive CD')
    data['valid_raifoil'] = good_r
    data['valid_cfd'] = ready & good_r
    data['delta_CD'] = (data.CD_c-data.CD_r).where(data.valid_cfd)
    data['delta_CL'] = (data.CL_c-data.CL_r).where(data.valid_cfd)
    return meta, data.reset_index(drop=True)


def triangles_for(valid, n):
    triangles = []
    for i in range(n-1):
        for j in range(n-1):
            a = i*n+j
            if valid[[a, a+1, a+n, a+n+1]].all():
                triangles.extend([[a, a+1, a+n+1], [a, a+n+1, a+n]])
    return np.asarray(triangles, dtype=int).reshape(-1, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--grid-size', type=int, default=22)
    args = parser.parse_args()
    root, n = args.root.resolve(), args.grid_size
    meta, data = load_results(root, n)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.tri as tri
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 16, 'font.weight': 'bold',
                         'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
                         'mathtext.default': 'bf', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    output = root / 'figures'
    output.mkdir(exist_ok=True)
    data.to_csv(output / f'comparison_{n}x{n}.csv', index=False)
    values = np.r_[data.loc[data.valid_raifoil, 'CD_r'], data.loc[data.valid_cfd, 'CD_c']]
    if not len(values):
        raise ValueError('No valid drag values')
    lo, hi = float(values.min()), float(values.max())
    norm = Normalize(lo, hi if hi > lo else lo+1e-6)
    levels = np.linspace(norm.vmin, norm.vmax, 15)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.12, right=.84, bottom=.23, top=.87, wspace=.18)
    x, y = data.X_UP.to_numpy(), data.Z_UP.to_numpy()
    for ax, title, field, valid_column in zip(axes, ['rAIFoil', 'CFD'], ['CD_r', 'CD_c'], ['valid_raifoil', 'valid_cfd']):
        valid = data[valid_column].to_numpy(bool)
        triangles = triangles_for(valid, n)
        if len(triangles):
            mesh = tri.Triangulation(x, y, triangles=triangles)
            z = np.nan_to_num(data[field].to_numpy(float))
            ax.tricontourf(mesh, z, levels=levels, cmap='Greens', norm=norm)
            ax.tricontour(mesh, z, levels=levels[1:-1], colors='black', linewidths=.45, alpha=.5)
        else:
            ax.scatter(x[valid], y[valid], c=data.loc[valid, field], cmap='Greens', norm=norm, s=25)
        ax.set_title(f'{title} ({int(valid.sum())}/{n*n})', fontsize=16)
        ax.set(xlim=(x.min(), x.max()), ylim=(y.min(), y.max()), xlabel=r'$x_{\mathrm{up}}/c$')
        ax.tick_params(direction='in')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.plot(meta['center_parameters']['X_UP'], meta['center_parameters']['Z_UP'],
                marker='*', markersize=20, color='white', markeredgecolor='black', markeredgewidth=1.3)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
    axes[0].set_ylabel(r'$z_{\mathrm{up}}/c$', rotation=0, labelpad=38)
    cax = fig.add_axes([.88, .27, .018, .52])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap='Greens'), cax=cax, boundaries=levels, drawedges=True)
    bar.locator = MaxNLocator(nbins=5)
    bar.formatter = FormatStrFormatter('%.3f' if hi-lo >= .004 else '%.4f')
    bar.update_ticks()
    cax.set_xlabel(r'$C_D$', labelpad=14)
    star = Line2D([], [], linestyle='none', marker='*', markersize=20,
                  color='white', markeredgecolor='black', markeredgewidth=1.3)
    fig.legend([star], ['Final unconstrained reference (not CFD optimum)'],
               loc='lower center', frameon=False)
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'cd_comparison_{n}x{n}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved comparison figures and CD/CL differences: {output}')


if __name__ == '__main__':
    main()
