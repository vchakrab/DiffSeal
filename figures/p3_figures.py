"""Figures of the submission, drawn from paper/sub/data/*.csv only.
Paper (binary, pareto and attacks: all six tables; ablation and order: three focus tables): binary (weights and thresholds), pareto,
ablation (price of masking privacy and budget split), order (cell order of Gum), attacks (requests above the bound, bars). Appendix (six tables): app_shapes, app_price, app_delta, app_order, app_split, app_attacks, app_attacks_hit.
Every setting has a bound factor alpha <= 1.6, so alpha * P < 1 for every target attribute. Default: eps_m = 0, delta = 0.
Every curve is an average over the requests of a table (attacks: a 95th percentile) and carries its 95% bootstrap interval as a shaded band.
Conventions (the same in every figure): Exp blue circles, solid; Gum orange triangles, dashed; Min black diamonds;
One red triangles, dotted; lower bound violet squares, dotted. Thin lines (0.8 pt) and small markers.
Output: paper/sub/figures/*.pdf (+ png previews)
Usage: python p3_figures.py"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch, FancyArrowPatch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from dseal.config import path

D = path('paper', 'sub', 'data'); OUT = path('paper', 'sub', 'figures'); os.makedirs(OUT, exist_ok=True)
rd = lambda f: pd.read_csv(f'{D}/{f}.csv')
PAR, ABL, REF, ORD, SPL, REQ, OPT = rd('pareto'), rd('ablation'), rd('reference'), rd('order'), rd('split'), rd('requests'), rd('optimality')
ATT = rd('attacks') if os.path.exists(f'{D}/attacks.csv') else None
HCL = rd('holoclean') if os.path.exists(f'{D}/holoclean.csv') else None   # HoloClean (x_holoclean_eval.py), alpha = 1.25
SIX = list(dict.fromkeys(PAR.name)); THREE = SIX[:3]
COL = dict(Exp='#2a78d6', Gum='#eb6834', Min='#1c1c1a', All='#8a8985', One='#1c1c1a')
MK = dict(Exp='o', Gum='^', Min='D', All='s', One='v')
# Display names (revision of 2026-11-25): the mechanisms Exp and Gum are called EMask and GMask in the paper.
LBL = dict(Exp='EMask', Gum='GMask')
LSM = dict(Exp='-', Gum=(0, (4, 1.5)))
CMAP = dict(Exp=plt.get_cmap('Blues'), Gum=plt.get_cmap('Oranges'))
plt.rcParams.update({'font.size': 6.5, 'axes.titlesize': 7, 'axes.labelsize': 6.5, 'legend.fontsize': 6, 'xtick.labelsize': 5.8,
                     'ytick.labelsize': 5.8, 'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#52514e', 'lines.linewidth': 0.8, 'lines.markersize': 2.2,
                     'legend.frameon': False, 'font.family': 'serif', 'axes.titlepad': 3.5, 'axes.labelpad': 1.5, 'pdf.fonttype': 42})
W2, W1 = 7.0, 3.33
DELTAS = [0.0, 0.01, 0.05, 0.1]
DSTY = [(0.35, 'o', (0, (1, 1.2))), (0.55, 's', (0, (4, 1.5))), (0.78, 'D', (0, (3, 1, 1, 1))), (1.0, '^', '-')]
VA = Line2D([], [], color='#1c1c1a', lw=0.7, ls=(0, (4, 2)), label='value-adapted mask (mask pattern unprotected)')
LBC = '#7b4fbf'
LB = Line2D([], [], color=LBC, lw=0.75, ls=(0, (1, 1.2)), marker='s', ms=1.8, label='lower bound for strict masking privacy')
# Every plotted value is an average over the requests of a table. Its 95% bootstrap interval (2,000 resamples of the requests,
# p1_results.py and p2_tables.py) is drawn as a wash in the color of the curve, below the curve.
BH = Patch(facecolor='#8a8985', alpha=0.34, lw=0, label='95% interval')


def band(ax, x, lo, hi, color, a=0.12):
    x, lo, hi = (np.asarray(v, float) for v in (x, lo, hi)); ok = ~(np.isnan(lo) | np.isnan(hi))
    if ok.any():
        ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=a, lw=0, zorder=1.5)


def title(ax, d, extra=''):
    ax.set_title(d + extra)


def tag(ax, text, color='#1c1c1a', loc='top'):
    """Short label inside a panel (mechanism or parameter value)."""
    y, va = (0.95, 'top') if loc == 'top' else (0.05, 'bottom')
    ax.text(0.04, y, text, transform=ax.transAxes, ha='left', va=va, fontsize=6.3, color=color, fontweight='bold', zorder=6)


def save(fig, name, legend=None, ncol=None, top=0.2, tight=True, ltitle=None):
    if legend:
        fig.legend(handles=legend, loc='upper center', ncol=ncol or len(legend), bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2, handletextpad=0.4,
                   title=ltitle, title_fontsize=6.3, borderpad=0.1, labelspacing=0.2)
    if tight:
        xl = getattr(fig, '_xl', None); H = fig.get_figheight()
        fig.tight_layout(pad=0.3, rect=(0, (0.11 / H if xl else 0), 1, 1 - (top / H if legend else 0)), h_pad=0.6, w_pad=0.6)
        if xl:
            fig.text(0.5, 0.012 / H, xl, ha='center', va='bottom', fontsize=6.5)
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=220); plt.close(fig)


def hm(m, label=None):
    return Line2D([], [], color=COL[m], marker=MK[m], ls=LSM.get(m, '-'), label=label or LBL.get(m, m))


def va_line(ax, d):
    x = REF[(REF.name == d) & REF.alpha_L.isin(sorted(PAR.alpha.unique()))].sort_values('alpha_L')
    band(ax, x.alpha_L, x.va_lo, x.va_hi, '#1c1c1a', 0.07)
    ax.plot(x.alpha_L, x.MR_value_adapted, color='#1c1c1a', lw=0.7, ls=(0, (4, 2)), zorder=2)


def mr_axes(ax, first):
    ax.set_ylim(-4, 104); ax.set_yticks([0, 50, 100]); ax.set_xlim(0.97, 1.63); ax.set_xticks([1.0, 1.2, 1.4, 1.6])
    if first:
        ax.set_ylabel('MR (%)')


# ---------------------------------------------------------------- Pareto: mask size against the bound factor (all tables)
def pareto(name):
    fig, axs = plt.subplots(1, len(SIX), figsize=(W2, 1.22), sharey=True)
    for i, (ax, d) in enumerate(zip(axs, SIX)):
        g = PAR[PAR.name == d]
        for m in ('Exp', 'Gum'):
            x = g[g.mech == m].sort_values('alpha'); band(ax, x.alpha, 100 - x.MR_hi, 100 - x.MR_lo, COL[m], 0.15)
            ax.plot(x.alpha, x.pct_of_min, color=COL[m], marker=MK[m], ls=LSM[m], zorder=3 if m == 'Exp' else 4)
        al = float(REQ[REQ.name == d].all_pct_of_min.iloc[0])
        ax.axhline(100, color=COL['Min'], lw=0.7, ls=(0, (4, 2)), zorder=2.6)
        if al <= 124:
            ax.axhline(al, color=COL['All'], lw=0.7, ls=(0, (1, 1.5)), zorder=2.6)
        else:
            ax.text(1.61, 123, f'All: {al:.0f}%' + r' $\uparrow$', ha='right', va='top', fontsize=5.2, color=COL['All'])
        ax.axhline(0, color=COL['One'], lw=0.7, zorder=1)
        title(ax, d); ax.set_xlim(0.985, 1.62); ax.set_xticks([1.0, 1.2, 1.4, 1.6]); ax.set_ylim(-5, 127); ax.set_yticks([0, 50, 100])
    axs[0].set_ylabel('mask size\n(% of Min)')
    fig._xl = r'bound factor $\alpha$'
    save(fig, name, [hm('Exp'), hm('Gum'), BH, Line2D([], [], color=COL['Min'], lw=0.7, ls=(0, (4, 2)), label='Min'),
                     Line2D([], [], color=COL['All'], lw=0.7, ls=(0, (1, 1.5)), label='All'), Line2D([], [], color=COL['One'], lw=0.7, label='One (no cell besides $c^*$)')], top=0.18)


# ---------------------------------------------------------------- price of masking privacy
def price(ds, name, w, h):
    """Mask reduction against the bound factor for the value-adapted mask (no masking privacy, no bound), for the lower bound
    of strict masking privacy with delta = 0 (smallest mask certified on the database and on its 8 sampled databases), and
    for Exp and Gum (eps_m = 0, delta = 0)."""
    fig, axs = plt.subplots(1, len(ds), figsize=(w, h), sharey=True)
    for i, (ax, d) in enumerate(zip(axs, ds)):
        va_line(ax, d)
        o = OPT[OPT.name == d].sort_values('alpha'); band(ax, o.alpha, o.bound_lo, o.bound_hi, LBC, 0.10)
        ax.plot(o.alpha, o.MR_bound_8, color=LBC, lw=0.75, ls=(0, (1, 1.2)), marker='s', ms=1.8, zorder=2.5)
        for m in ('Gum', 'Exp'):
            x = PAR[(PAR.name == d) & (PAR.mech == m)].sort_values('alpha'); band(ax, x.alpha, x.MR_lo, x.MR_hi, COL[m], 0.13)
            ax.plot(x.alpha, x.MR, color=COL[m], marker=MK[m], ls=LSM[m], zorder=3 if m == 'Gum' else 4)
        title(ax, d); mr_axes(ax, i == 0)
        if len(ds) == 3:
            ax.set_xticks([1.0, 1.3, 1.6])
    fig._xl = r'bound factor $\alpha$'
    save(fig, name, [VA, LB, BH, hm('Exp'), hm('Gum')] if w < 4 else [VA, LB, hm('Exp'), hm('Gum'), BH], ncol=2 if w < 4 else 5, top=0.44 if w < 4 else 0.18)


# ---------------------------------------------------------------- ablations of the paper: price of masking privacy and budget split
def ablation(ds, name):
    """Two sets of panels for the three focus tables, one figure across both columns.
    (a)-(c): mask reduction against the bound factor for the value-adapted mask, the lower bound of strict masking privacy,
             Exp and Gum (eps_m = 0, delta = 0); Exps. 2 and 3.
    (d)-(f): a fixed bound factor alpha (1.2 and 1.6) split between eps_m and alpha_L, delta = 5%; Exp. 5."""
    from matplotlib.gridspec import GridSpec
    AS = [(1.2, 0.5, (0, (1, 1.2))), (1.6, 0.95, '-')]
    fig = plt.figure(figsize=(W2, 1.56))
    gs = GridSpec(1, 7, figure=fig, width_ratios=[1, 1, 1, 0.34, 1, 1, 1])
    axs = [fig.add_subplot(gs[0, k]) for k in (0, 1, 2, 4, 5, 6)]
    for i, d in enumerate(ds):
        ax = axs[i]
        va_line(ax, d)
        o = OPT[OPT.name == d].sort_values('alpha'); band(ax, o.alpha, o.bound_lo, o.bound_hi, LBC, 0.10)
        ax.plot(o.alpha, o.MR_bound_8, color=LBC, lw=0.75, ls=(0, (1, 1.2)), marker='s', ms=1.8, zorder=2.5)
        for m in ('Gum', 'Exp'):
            x = PAR[(PAR.name == d) & (PAR.mech == m)].sort_values('alpha'); band(ax, x.alpha, x.MR_lo, x.MR_hi, COL[m], 0.13)
            ax.plot(x.alpha, x.MR, color=COL[m], marker=MK[m], ls=LSM[m], zorder=3 if m == 'Gum' else 4)
        title(ax, f'({"abc"[i]}) {d}'); mr_axes(ax, i == 0); ax.set_xticks([1.0, 1.3, 1.6])
        ax = axs[3 + i]
        for m in ('Exp', 'Gum'):
            for a, sh, ls in AS:
                x = SPL[(SPL.name == d) & (SPL.mech == m) & np.isclose(SPL.alpha, a)].sort_values('share')
                band(ax, 100 * x.share, x.MR_lo, x.MR_hi, CMAP[m](sh), 0.11)
                ax.plot(100 * x.share, x.MR, color=CMAP[m](sh), marker=MK[m], ls=ls, ms=2.0, lw=0.75, zorder=3)
        title(ax, f'({"def"[i]}) {d}'); ax.set_ylim(-4, 104); ax.set_yticks([0, 50, 100]); ax.set_xlim(-6, 106); ax.set_xticks([0, 50, 100])
        if i == 0:
            ax.set_ylabel('MR (%)')
    for k in (1, 2, 4, 5):
        axs[k].set_yticklabels([])
    H = fig.get_figheight()
    fig.tight_layout(pad=0.3, rect=(0, 0.11 / H, 1, 1 - 0.40 / H), w_pad=0.5)
    xl = [(axs[0].get_position().x0 + axs[2].get_position().x1) / 2, (axs[3].get_position().x0 + axs[5].get_position().x1) / 2]
    kw = dict(loc='upper center', handlelength=2.2, columnspacing=1.2, handletextpad=0.4, borderpad=0.1, labelspacing=0.2)
    fig.legend(handles=[VA, LB, hm('Exp'), hm('Gum'), BH], ncol=2, bbox_to_anchor=(xl[0], 1.0), **kw)
    fig.legend(handles=[Line2D([], [], color=CMAP[m](sh), marker=MK[m], ls=ls, ms=2.1, lw=0.75, label=f'{LBL[m]}, $\\alpha={a:g}$') for m in ('Exp', 'Gum') for a, sh, ls in AS]
               + [Patch(facecolor='#8a8985', alpha=0.34, lw=0, label='95% interval')], ncol=3, bbox_to_anchor=(xl[1], 1.0), **kw)
    fig.text(xl[0], 0.012 / H, r'bound factor $\alpha$', ha='center', va='bottom', fontsize=6.5)
    fig.text(xl[1], 0.012 / H, r'share of $\ln\alpha$ given to $\varepsilon_m = \ln\alpha_M$ (%)', ha='center', va='bottom', fontsize=6.5)
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=220); plt.close(fig)


# ---------------------------------------------------------------- failure budget
def delta_panel(ax, d, m):
    for dl, (sh, mk, ls) in zip(DELTAS, DSTY):
        x = ABL[(ABL.name == d) & (ABL.mech == m) & np.isclose(ABL.delta, dl)].sort_values('alpha_L')
        band(ax, x.alpha_L, x.MR_lo, x.MR_hi, CMAP[m](sh), 0.10)
        ax.plot(x.alpha_L, x.MR, color=CMAP[m](sh), marker=mk, ls=ls, ms=2.0, lw=0.75, zorder=3)


def delta_handles():
    g = plt.get_cmap('Greys')
    return [Line2D([], [], color=g(sh), marker=mk, ls=ls, ms=2.1, lw=0.75, label=f'$\\delta={100 * dl:g}\\%$') for dl, (sh, mk, ls) in zip(DELTAS, DSTY)] + [BH]


def delta(ds, name, mechs=('Exp', 'Gum')):
    """Appendix: mask reduction for four failure budgets (eps_m = 0), one row per mechanism."""
    fig, axs = plt.subplots(len(mechs), len(ds), figsize=(W2, 1.42 * len(mechs) + 0.2), sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(mechs):
        for j, d in enumerate(ds):
            delta_panel(axs[i][j], d, m); title(axs[i][j], d); tag(axs[i][j], LBL[m], COL[m]); mr_axes(axs[i][j], j == 0)
    fig._xl = r'bound factor $\alpha$'
    save(fig, name, delta_handles(), top=0.18)


# ---------------------------------------------------------------- cell order of Gum
def order(ds, name, w, h):
    STY = [('one-pass', COL['Gum'], '^', (0, (4, 1.5)), 'one-pass order (GMask)'), ('schema', '#52514e', 's', '-', 'schema order'), ('random', '#a3a29c', 'D', (0, (1, 1.2)), 'random order')]
    fig, axs = plt.subplots(1, len(ds), figsize=(w, h), sharey=True)
    for i, (ax, d) in enumerate(zip(axs, ds)):
        for o, c, mk, ls, lab in STY:
            x = ORD[(ORD.name == d) & (ORD.order == o)].sort_values('alpha'); band(ax, x.alpha, x.MR_lo, x.MR_hi, c, 0.13)
            ax.plot(x.alpha, x.MR, color=c, marker=mk, ls=ls, ms=2.0, lw=0.75, zorder=4 if o == 'one-pass' else 3)
        title(ax, d); mr_axes(ax, i == 0); ax.set_xticks([1.0, 1.3, 1.6] if len(ds) == 3 else [1.0, 1.2, 1.4, 1.6])
    fig._xl = r'bound factor $\alpha$'
    save(fig, name, [Line2D([], [], color=c, marker=mk, ls=ls, ms=2.1, lw=0.75, label=lab) for o, c, mk, ls, lab in STY] + [BH], ncol=2 if w < 4 else 4, top=0.3 if w < 4 else 0.18)



# ---------------------------------------------------------------- splitting a fixed total factor
def split(ds, name):
    AS = [(1.2, 0.45, 'o', (0, (1, 1.2))), (1.4, 0.7, 's', (0, (4, 1.5))), (1.6, 1.0, '^', '-')]
    panels = [(d, m) for d in ds for m in ('Exp', 'Gum')] if len(ds) == 3 else [(d, m) for m in ('Exp', 'Gum') for d in ds]
    nr = 1 if len(ds) == 3 else 2; nc = 6 if len(ds) == 3 else len(ds)
    fig, axs = plt.subplots(nr, nc, figsize=(W2, 1.42 * nr + 0.2), sharex=True, sharey=True, squeeze=False)
    for k, (d, m) in enumerate(panels):
        ax = axs.ravel()[k]
        for a, sh, mk, ls in AS:
            x = SPL[(SPL.name == d) & (SPL.mech == m) & np.isclose(SPL.alpha, a)].sort_values('share')
            band(ax, 100 * x.share, x.MR_lo, x.MR_hi, CMAP[m](sh), 0.11)
            ax.plot(100 * x.share, x.MR, color=CMAP[m](sh), marker=mk, ls=ls, ms=2.1, lw=0.75, zorder=3)
        title(ax, d); tag(ax, LBL[m], COL[m], 'bottom'); ax.set_ylim(-4, 104); ax.set_yticks([0, 50, 100]); ax.set_xlim(-5, 105); ax.set_xticks([0, 25, 50, 75, 100])
        if k % nc == 0:
            ax.set_ylabel('MR (%)')
    fig._xl = r'share of $\ln\alpha$ given to $\varepsilon_m = \ln\alpha_M$ (%)'
    g = plt.get_cmap('Greys')
    save(fig, name, [Line2D([], [], color=g(sh), marker=mk, ls=ls, ms=2.1, lw=0.75, label=f'bound factor $\\alpha={a:g}$') for a, sh, mk, ls in AS] + [BH], top=0.18)


# ---------------------------------------------------------------- attacks across the bound factor
ASTY = dict(One=('#c0392b', 'v', (0, (1, 1.2)), 'One (only $c^*$ deleted)'), Min=('#1c1c1a', 'D', '-', 'Min'), Exp=(COL['Exp'], 'o', '-', 'EMask'), Gum=(COL['Gum'], '^', (0, (4, 1.5)), 'GMask'))


def attack_lines(ax, d, col, scale=100.0):
    for m in ('One', 'Min', 'Gum', 'Exp'):
        c, mk, ls, _ = ASTY[m]
        x = ATT[(ATT.name == d) & (ATT.mech == m)].sort_values('alpha')
        if f'{col}_lo' in x:
            band(ax, x.alpha, scale * x[f'{col}_lo'], scale * x[f'{col}_hi'], c, 0.13)
        ax.plot(x.alpha, scale * x[col], color=c, marker=mk, ls=ls, ms=2.0, lw=0.75, mfc='#ffffff' if m == 'Min' else c, mew=0.6, zorder=dict(One=3, Min=4, Gum=5, Exp=6)[m])
    ax.set_xlim(0.96, 1.64); ax.set_xticks([1.0, 1.3, 1.6]); ax.set_xticklabels(['1', '1.3', '1.6'])


YF = 2.3      # upper end of the axis of the belief factor


def factor_panel(ax, d, k):
    """95th percentile over the requests of the belief factor (belief in the deleted value divided by the baseline P) against
    the bound factor alpha. alpha-Seal bounds the factor by alpha (diagonal); the region between 1 (what remains after Seal)
    and alpha is the leakage that the bound admits (shaded)."""
    xs = np.array([1.0, 1.6])
    ax.fill_between(xs, [1.0, 1.0], xs, color='#8a8985', alpha=0.13, lw=0, zorder=1)
    ax.plot(xs, xs, color='#1c1c1a', lw=0.7, ls=(0, (4, 2)), zorder=2); ax.axhline(1.0, color='#8a8985', lw=0.5, zorder=1.2)
    for m in ('One', 'Min', 'Gum', 'Exp'):
        c, mk, ls, _ = ASTY[m]
        x = ATT[(ATT.name == d) & (ATT.mech == m)].sort_values('alpha'); y = x[f'{k}_q95'].values
        if m == 'One' and y.min() > YF:                                      # off the scale: say so in the panel
            ax.text(1.6, YF - 0.04, f'One: {y.min():.1f}' + r' $\uparrow$', ha='right', va='top', fontsize=5.4, color=c); continue
        band(ax, x.alpha, x[f'{k}_q95_lo'], np.minimum(x[f'{k}_q95_hi'], YF + 1), c, 0.13)
        ax.plot(x.alpha, y, color=c, marker=mk, ls=ls, ms=2.0, lw=0.75, mfc='#ffffff' if m == 'Min' else c, mew=0.6, zorder=dict(One=3, Min=4, Gum=5, Exp=6)[m])
    ax.set_xlim(0.96, 1.64); ax.set_xticks([1.0, 1.3, 1.6]); ax.set_xticklabels(['1', '1.3', '1.6']); ax.set_ylim(0.84, YF); ax.set_yticks([1.0, 1.5, 2.0])


AKIND = (('dep', 'adversary of the model'), ('ml', 'learned imputer'))
AH = [Line2D([], [], color=ASTY[m][0], marker=ASTY[m][1], ls=ASTY[m][2], ms=2.2, lw=0.75, mfc='#ffffff' if m == 'Min' else ASTY[m][0], mew=0.6, label=ASTY[m][3]) for m in ('One', 'Min', 'Exp', 'Gum')] \
    + [Line2D([], [], color='#1c1c1a', lw=0.7, ls=(0, (4, 2)), label=r'bound $\alpha$'), BH]


def attacks(ds, name, a=1.25):
    """Paper (revision of 2026-11-25: one row instead of two): share of the requests on which an attacker's belief in the
    deleted value exceeds the bound a * P, per table, for the releases One, Min, Exp (EMask) and Gum (GMask). For each
    release, the hatched bar is the adversary of the model, the solid bar the learned imputer and, if holoclean.csv exists,
    the dotted bar HoloClean (calibrated; 100 requests per table). The whisker is the 95%
    bootstrap interval over the requests; the number above a bar is its value in percent ("0": no request above the bound)."""
    MS = ('One', 'Min', 'Exp', 'Gum'); BC = dict(One=ASTY['One'][0], Min='#52514e', Exp=COL['Exp'], Gum=COL['Gum'])
    XL = dict(One='One', Min='Min', Exp='EMask', Gum='GMask')
    KS = (('dep', -0.27), ('ml', 0.0), ('hc', 0.27)) if HCL is not None else (('dep', -0.205), ('ml', 0.205)); WB = 0.26 if HCL is not None else 0.38
    fig, axs = plt.subplots(1, len(ds), figsize=(W2, 1.12), sharey=True)
    for c, d in enumerate(ds):
        ax = axs[c]; ax.grid(False); ax.yaxis.grid(True)
        for j, m in enumerate(MS):
            x = ATT[(ATT.name == d) & (ATT.mech == m) & np.isclose(ATT.alpha, a)].iloc[0]
            for k, dx in KS:
                if k == 'hc':
                    h = HCL[(HCL.name == d) & (HCL.mech == m) & HCL.calibrated].iloc[0]
                    v, lo, hi = 100 * h.exceed, 100 * h.exceed_lo, 100 * h.exceed_hi
                else:
                    v, lo, hi = 100 * x[f'{k}_exceed'], 100 * x[f'{k}_exceed_lo'], 100 * x[f'{k}_exceed_hi']
                xp = j + dx
                if k == 'dep':
                    ax.bar(xp, v, width=WB, facecolor='#ffffff', edgecolor=BC[m], hatch='//////', lw=0.5, zorder=2)
                elif k == 'hc':
                    ax.bar(xp, v, width=WB, facecolor='#ffffff', edgecolor=BC[m], hatch='.....', lw=0.5, zorder=2)
                else:
                    ax.bar(xp, v, width=WB, color=BC[m], lw=0, zorder=2)
                if hi > 0:
                    ax.plot([xp, xp], [lo, hi], color='#1c1c1a', lw=0.5, zorder=3)
                    for y in (lo, hi):
                        ax.plot([xp - 0.06, xp + 0.06], [y, y], color='#1c1c1a', lw=0.5, zorder=3)
                ax.text(xp, max(v, hi) + 1.5, '0' if v < 0.05 else f'{v:.0f}' if (v >= 10 or HCL is not None) else f'{v:.1f}', ha='center', va='bottom',
                        fontsize=3.9 if HCL is not None else 4.4, color=BC[m], fontweight='bold', zorder=4)
        ax.set_ylim(0, 62); ax.set_yticks([0, 30, 60]); ax.set_xlim(-0.6, len(MS) - 0.4); ax.set_xticks(range(len(MS)))
        ax.set_xticklabels([]); ax.tick_params(axis='x', length=0)
        title(ax, d)
    axs[0].set_ylabel('requests above\nthe bound (%)', fontsize=6.0)
    leg = [Patch(facecolor='#ffffff', edgecolor='#52514e', hatch='//////', lw=0.5, label='adversary of the model'),
           Patch(facecolor='#52514e', lw=0, label='learned imputer')] \
        + ([Patch(facecolor='#ffffff', edgecolor='#52514e', hatch='.....', lw=0.5, label='HoloClean')] if HCL is not None else []) \
        + [Line2D([], [], color='#1c1c1a', lw=0.5, label='95% interval')] \
        + [Patch(facecolor=BC[m], lw=0, label=XL[m] + (' (only $c^*$ deleted)' if m == 'One' else '')) for m in MS]
    fig.legend(handles=leg, loc='upper center', ncol=len(leg), bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=0.8, handletextpad=0.4, borderpad=0.1)
    H = fig.get_figheight()
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 1 - 0.17 / H), w_pad=0.4)
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=220); plt.close(fig)


def attacks_grid(ds, name, a=1.25):
    """Paper (revision of 2026-11-25, replaces the bar chart of attacks()): share (%) of the requests on which an attacker's
    belief in the deleted value exceeds the bound a * P, as a table of shaded cells. Rows: tables. Column groups: the
    releases One, Min, EMask (Exp) and GMask (Gum); within a group, the adversary of the model, the learned imputer and,
    if holoclean.csv exists, HoloClean (calibrated). Darker cells: more requests above the bound. The intervals are in
    the tables of App. E."""
    MS = ('One', 'Min', 'Exp', 'Gum'); XL = dict(One='One (only $c^*$ deleted)', Min='Min', Exp='EMask', Gum='GMask')
    AT = [('dep', 'model'), ('ml', 'imputer')] + ([('hc', 'HoloClean')] if HCL is not None else [])
    na, gap, cw = len(AT), 0.45, 1.0
    cm = plt.get_cmap('Reds'); VMAX = 50.0
    fig = plt.figure(figsize=(W2, 0.30 + 0.112 * len(ds)))
    ax = fig.add_axes([0.105, 0.0, 0.895, 1.0]); ax.axis('off'); ax.grid(False)
    nr = len(ds); top = nr + 1.75
    for g, m in enumerate(MS):
        x0 = g * (na * cw + gap)
        ax.text(x0 + na * cw / 2, nr + 1.2, XL[m], ha='center', va='center', fontsize=6.6, fontweight='bold',
                color=dict(One=ASTY['One'][0], Min='#1c1c1a', Exp=COL['Exp'], Gum=COL['Gum'])[m])
        ax.plot([x0 + 0.08, x0 + na * cw - 0.08], [nr + 0.88, nr + 0.88], color='#8a8985', lw=0.5)
        for k, (key, lab) in enumerate(AT):
            ax.text(x0 + (k + 0.5) * cw, nr + 0.45, lab, ha='center', va='center', fontsize=5.6, color='#52514e', style='italic')
            for i, d in enumerate(ds):
                if key == 'hc':
                    v = 100 * float(HCL[(HCL.name == d) & (HCL.mech == m) & HCL.calibrated].exceed.iloc[0])
                else:
                    v = 100 * float(ATT[(ATT.name == d) & (ATT.mech == m) & np.isclose(ATT.alpha, a)][f'{key}_exceed'].iloc[0])
                y = nr - 1 - i
                ax.add_patch(Rectangle((x0 + k * cw + 0.03, y + 0.05), cw - 0.06, 0.9, facecolor=cm(0.04 + 0.8 * min(v, VMAX) / VMAX) if v >= 0.05 else '#f6f5f2',
                                       edgecolor='none'))
                ax.text(x0 + (k + 0.5) * cw, y + 0.5, '0' if v < 0.05 else (f'{v:.1f}' if v < 10 and key != 'hc' else f'{v:.0f}'), ha='center', va='center',
                        fontsize=5.8, color='#ffffff' if v > 0.55 * VMAX else '#1c1c1a')
    for i, d in enumerate(ds):
        ax.text(-0.12, nr - 1 - i + 0.5, d, ha='right', va='center', fontsize=6.2)
    ax.set_xlim(-0.05, len(MS) * (na * cw + gap) - gap + 0.02); ax.set_ylim(0, top)
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=220); plt.close(fig)


def attacks_rows(ds, name, a=1.25):
    """Paper (revision of 2026-11-25, one column; replaces attacks_grid): share (%) of the requests on which an attacker's
    belief in the deleted value exceeds the bound a * P. Per table three rows (adversary of the model, learned imputer,
    HoloClean), and one column per release (One, Min, EMask, GMask), so that the releases are compared side by side for the
    same attacker and requests. Darker cells: more requests above the bound."""
    MS = ('One', 'Min', 'Exp', 'Gum'); XL = dict(One='One', Min='Min', Exp='EMask', Gum='GMask')
    HC_ = dict(One=ASTY['One'][0], Min='#1c1c1a', Exp=COL['Exp'], Gum=COL['Gum'])
    AT = [('dep', 'model'), ('ml', 'imputer')] + ([('hc', 'HoloClean')] if HCL is not None else [])
    cm = plt.get_cmap('Reds'); VMAX = 50.0; rh, gap = 1.0, 0.3
    nrow = len(ds) * len(AT); H = len(ds) * len(AT) * rh + (len(ds) - 1) * gap
    fig = plt.figure(figsize=(W1, 0.2 + 0.085 * (H + 1.3)))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0]); ax.axis('off'); ax.grid(False)
    xl0, xa0, xc0, cw = 0.0, 3.05, 4.95, 1.55                      # x: table label, attacker label, first cell column, cell width
    for g, m in enumerate(MS):
        ax.text(xc0 + (g + 0.5) * cw, H + 0.75, XL[m], ha='center', va='center', fontsize=6.4, fontweight='bold', color=HC_[m])
    y = H
    for i, d in enumerate(ds):
        y0 = y
        for k, (key, lab) in enumerate(AT):
            y -= rh
            ax.text(xa0 + 1.75, y + 0.5, lab, ha='right', va='center', fontsize=5.5, color='#52514e', style='italic')
            for g, m in enumerate(MS):
                if key == 'hc':
                    v = 100 * float(HCL[(HCL.name == d) & (HCL.mech == m) & HCL.calibrated].exceed.iloc[0])
                else:
                    v = 100 * float(ATT[(ATT.name == d) & (ATT.mech == m) & np.isclose(ATT.alpha, a)][f'{key}_exceed'].iloc[0])
                ax.add_patch(Rectangle((xc0 + g * cw + 0.04, y + 0.06), cw - 0.08, rh - 0.12, edgecolor='none',
                                       facecolor=cm(0.04 + 0.8 * min(v, VMAX) / VMAX) if v >= 0.05 else '#f6f5f2'))
                ax.text(xc0 + (g + 0.5) * cw, y + 0.5, '0' if v < 0.05 else (f'{v:.1f}' if v < 10 and key != 'hc' else f'{v:.0f}'),
                        ha='center', va='center', fontsize=5.4, color='#ffffff' if v > 0.55 * VMAX else '#1c1c1a')
        ax.text(xl0, (y0 + y) / 2, d, ha='left', va='center', fontsize=6.2)
        if i < len(ds) - 1:
            ax.plot([xl0, xc0 + len(MS) * cw], [y - gap / 2, y - gap / 2], color='#d6d5d0', lw=0.4)
            y -= gap
    ax.set_xlim(-0.05, xc0 + len(MS) * cw + 0.02); ax.set_ylim(-0.1, H + 1.3)
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=300); plt.close(fig)


def attacks_six(ds, name):
    """Appendix: all six tables, one row per attacker."""
    fig, axs = plt.subplots(2, len(ds), figsize=(W2, 2.7), sharex=True, sharey=True)
    for i, (k, lab) in enumerate(AKIND):
        for j, d in enumerate(ds):
            factor_panel(axs[i][j], d, k); title(axs[i][j], d)
        axs[i][0].set_ylabel(f'belief / baseline $P$ (95th pct.)\n{lab}')
    fig._xl = r'bound factor $\alpha$'
    save(fig, name, AH, top=0.18)


def attacks_hit(ds, name):
    fig, axs = plt.subplots(2, len(ds), figsize=(W2, 2.5), sharex=True, sharey=True)
    for i, (k, lab) in enumerate(AKIND):
        for j, d in enumerate(ds):
            attack_lines(axs[i][j], d, f'{k}_hit'); title(axs[i][j], d); axs[i][j].set_ylim(-4, 104); axs[i][j].set_yticks([0, 50, 100])
        axs[i][0].set_ylabel(f'top guess correct (%)\n{lab}')
    fig._xl = r'bound factor $\alpha$'
    save(fig, name, [Line2D([], [], color=ASTY[m][0], marker=ASTY[m][1], ls=ASTY[m][2], ms=2.2, lw=0.75, mfc='#ffffff' if m == 'Min' else ASTY[m][0], mew=0.6, label=ASTY[m][3]) for m in ('One', 'Min', 'Exp', 'Gum')] + [BH], top=0.18)


# Six tables in one panel (binary): one color and marker per table. Blue and orange stay reserved for Exp and Gum.
TCOL = ['#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948', '#2a7fc1', '#8a5a2b']
TMK = ['o', '^', 's', 'D', 'v', 'X', 'P', 'h']


def binary(name, tmax=0.5):
    """Weights of the discovered RDRs and the effect of a threshold on them (introduction; data of Exp. 8).
    (a) RDRs with a weight below the threshold, (b) auxiliary deletions of Min avoided when only the RDRs with a weight
    of at least the threshold are blocked, (c) requests whose leakage under all RDRs then exceeds the bound for alpha = 1.25."""
    B = rd('binary'); B = B[B.theta <= tmax + 1e-9]
    fig, axs = plt.subplots(1, 3, figsize=(W1, 1.48), sharey=True)
    for i, d in enumerate(SIX):
        b = B[B.name == d].sort_values('theta'); w = pd.read_csv(f'{D}/rdrs/{d}.csv').weight.values
        kw = dict(color=TCOL[i], marker=TMK[i], ms=2.4, mew=0, lw=0.8, zorder=3 + i)
        axs[0].plot(b.theta, [100 * (w < t).mean() for t in b.theta], **kw)
        band(axs[1], b.theta, b.MR_lo, b.MR_hi, TCOL[i], 0.10); band(axs[2], b.theta, b['above_1.25_lo'], b['above_1.25_hi'], TCOL[i], 0.10)
        axs[1].plot(b.theta, b.MR, **kw)
        axs[2].plot(b.theta, b['above_1.25'], **kw)
    for ax, t in zip(axs, ('(a) Dependencies\nignored', '(b) Deletions\navoided', '(c) Requests\nabove the bound')):
        ax.set_title(t, fontsize=6.3, linespacing=0.95); ax.set_ylim(-4, 104); ax.set_yticks([0, 50, 100]); ax.set_xlim(-0.02, tmax + 0.02); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_xticklabels(['0', '.1', '.2', '.3', '.4', '.5'])
    axs[0].set_ylabel('share (%)')
    fig._xl = 'threshold on the weights'
    save(fig, name, legend=[Line2D([], [], color=TCOL[i], marker=TMK[i], ms=2.6, mew=0, lw=0.8, label=d) for i, d in enumerate(SIX)] + [BH], ncol=3, top=0.42)


def shapes3(ds, name, w=1.62, h=1.02):
    """Paper (revision of 2026-11-25), beside Table 2: the attributes (nodes) that the RDRs of the three focus tables connect,
    as in app_shapes but without legend (the caption explains the line styles)."""
    PRI = rd('priors')
    fig, axs = plt.subplots(1, len(ds), figsize=(w, h))
    for ax, d in zip(axs, ds):
        R = pd.read_csv(f'{D}/rdrs/{d}.csv', dtype={'premise': str, 'condition': str}); att = list(PRI[PRI.name == d].attribute)
        ang = {a: np.pi / 2 - 2 * np.pi * k / len(att) for k, a in enumerate(att)}; pos = {a: (np.cos(t), np.sin(t)) for a, t in ang.items()}
        cond = R.condition.notna() & (R.condition.astype(str).str.strip() != '') & (R.condition.astype(str) != 'nan')
        edges = {}
        for r, c in zip(R.itertuples(), cond):
            src = [x.strip() for x in str(r.premise).split(',') if x.strip() and x.strip() != 'nan'] + ([str(r.condition).split('=')[0].strip()] if c else [])
            for a in src:
                if a in pos and r.head in pos and a != r.head:
                    edges[(a, r.head, bool(c))] = True
        for (a, hd, c) in sorted(edges, key=lambda e: e[2], reverse=True):
            ax.add_patch(FancyArrowPatch(pos[a], pos[hd], connectionstyle=f"arc3,rad={0.32 if c else 0.12}", arrowstyle='-|>', mutation_scale=2.2, shrinkA=1.4, shrinkB=1.4,
                                         lw=0.3, ls=(0, (3, 1.2)) if c else '-', color=COL['Gum'] if c else COL['Exp'], alpha=0.9, zorder=2 if c else 3))
        ax.scatter([p[0] for p in pos.values()], [p[1] for p in pos.values()], s=2.5, facecolor='#ffffff', edgecolor='#1c1c1a', linewidth=0.4, zorder=5)
        ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.18, 1.18); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'{d}\n{int((~cond).sum())} + {int(cond.sum())} RDRs', fontsize=4.6, linespacing=1.0, pad=1.0)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.12, top=0.80, wspace=0.06)
    fig.legend(handles=[Line2D([], [], color=COL['Exp'], lw=0.6, label='unconditional'),
                        Line2D([], [], color=COL['Gum'], lw=0.6, ls=(0, (3, 1.2)), label='conditional')],
               loc='lower center', ncol=2, fontsize=4.4, handlelength=1.6, columnspacing=0.8, handletextpad=0.3, borderpad=0.0, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=300); plt.close(fig)


def shapes(name):
    """Appendix: attributes (nodes, in the order of the schema) connected by the RDRs of a table. An arrow leads from every
    premise attribute and from the condition attribute of an RDR to its head; parallel arrows are drawn once."""
    PRI = rd('priors')
    fig, axs = plt.subplots(1, len(SIX), figsize=(W2, 1.75))
    for ax, d in zip(axs, SIX):
        R = pd.read_csv(f'{D}/rdrs/{d}.csv', dtype={'premise': str, 'condition': str}); att = list(PRI[PRI.name == d].attribute)
        ang = {a: np.pi / 2 - 2 * np.pi * k / len(att) for k, a in enumerate(att)}; pos = {a: (np.cos(t), np.sin(t)) for a, t in ang.items()}
        cond = R.condition.notna() & (R.condition.astype(str).str.strip() != '') & (R.condition.astype(str) != 'nan')
        edges = {}
        for r, c in zip(R.itertuples(), cond):
            src = [x.strip() for x in str(r.premise).split(',') if x.strip() and x.strip() != 'nan'] + ([str(r.condition).split('=')[0].strip()] if c else [])
            for a in src:
                if a in pos and r.head in pos and a != r.head:
                    edges[(a, r.head, bool(c))] = True
        for (a, h, c) in sorted(edges, key=lambda e: e[2], reverse=True):       # conditional below, unconditional on top
            ax.add_patch(FancyArrowPatch(pos[a], pos[h], connectionstyle=f"arc3,rad={0.32 if c else 0.12}", arrowstyle='-|>', mutation_scale=3.2, shrinkA=2.2, shrinkB=2.2,
                                         lw=0.45, ls=(0, (3, 1.2)) if c else '-', color=COL['Gum'] if c else COL['Exp'], alpha=0.9, zorder=2 if c else 3))
        ax.scatter([p[0] for p in pos.values()], [p[1] for p in pos.values()], s=7, facecolor='#ffffff', edgecolor='#1c1c1a', linewidth=0.6, zorder=5)
        ax.set_xlim(-1.32, 1.32); ax.set_ylim(-1.32, 1.32); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'{d}\n{int((~cond).sum())} + {int(cond.sum())} rules', fontsize=6.5, linespacing=1.0)
    save(fig, name, [Line2D([], [], color=COL['Exp'], lw=0.8, label='unconditional'), Line2D([], [], color=COL['Gum'], lw=0.8, ls=(0, (3, 1.2)), label='conditional')], top=0.2)


pareto('pareto'); shapes('app_shapes'); shapes3(THREE, 'shapes')
ablation(THREE, 'ablation'); price(SIX, 'app_price', W2, 1.45)
delta(SIX, 'app_delta'); order(THREE, 'order', W1, 1.32); order(SIX, 'app_order', W2, 1.35)
split(SIX, 'app_split')
if ATT is not None:
    attacks_six(SIX, 'app_attacks'); attacks_hit(SIX, 'app_attacks_hit')
binary('binary')
print('figures written to', OUT)
