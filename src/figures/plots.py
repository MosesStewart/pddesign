import numpy as np, pandas as pd
from matplotlib import pyplot as plt

def _binned_means(R, Y, cutoff, bw_neg, bw_pos, nbins=10):
    """Bin midpoints and mean of Y in `nbins` equal-width bins on [cutoff - bw_neg, cutoff)
    and on [cutoff, cutoff + bw_pos]. Observations with a nan in R or Y are dropped, and
    bins that are empty (or whose mean is nan) are skipped."""
    R = np.asarray(R, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float).ravel()
    keep = ~(np.isnan(R) | np.isnan(Y))
    R, Y = R[keep], Y[keep]

    xs, ys = [], []
    for lo, hi, side in [(cutoff - bw_neg, cutoff, '-'), (cutoff, cutoff + bw_pos, '+')]:
        edges = np.linspace(lo, hi, nbins + 1)
        for k in range(nbins):
            if side == '-':      # '-' side is D < cutoff, so the cutoff itself is excluded
                in_bin = (R >= edges[k]) & (R < edges[k + 1])
            else:                # '+' side is D >= cutoff; last bin includes its right edge
                in_bin = (R >= edges[k]) & ((R < edges[k + 1]) | ((k == nbins - 1) & (R == edges[k + 1])))
            if not in_bin.any():
                continue
            ybar = Y[in_bin].mean()
            if np.isnan(ybar):
                continue
            xs.append(0.5 * (edges[k] + edges[k + 1]))
            ys.append(ybar)
    return np.array(xs), np.array(ys)

def _add_side_brackets(ax, res, color, x_offset_neg=-0.2, x_offset_pos=0.2,
                       show_pos=True, show_neg=True,
                       pos_color=None, neg_color=None, cutoff = 0, cap = 0.4):
    if pos_color is None:
        pos_color = color
    if neg_color is None:
        neg_color = color

    if show_pos:
        xb = cutoff + x_offset_pos
        lo, hi, est = res.left_ci_pos, res.right_ci_pos, res.est_pos
        ax.plot([xb, xb], [lo, hi],
                color=pos_color, linewidth=1.5, solid_capstyle='butt', zorder=4)
        ax.plot([xb - cap, xb + cap], [lo, lo], color=pos_color, linewidth=1.5, zorder=4)
        ax.plot([xb - cap, xb + cap], [hi, hi], color=pos_color, linewidth=1.5, zorder=4)
        ax.plot([cutoff, xb], [est, lo],
                color=pos_color, linewidth=0.8, linestyle=':', alpha=0.7, zorder=4)
        ax.plot([cutoff, xb], [est, hi],
                color=pos_color, linewidth=0.8, linestyle=':', alpha=0.7, zorder=4)

    if show_neg:
        xb = cutoff + x_offset_neg
        lo, hi, est = res.left_ci_neg, res.right_ci_neg, res.est_neg
        ax.plot([xb, xb], [lo, hi],
                color=neg_color, linewidth=1.5, solid_capstyle='butt', zorder=4)
        ax.plot([xb - cap, xb + cap], [lo, lo], color=neg_color, linewidth=1.5, zorder=4)
        ax.plot([xb - cap, xb + cap], [hi, hi], color=neg_color, linewidth=1.5, zorder=4)
        ax.plot([cutoff, xb], [est, lo],
                color=neg_color, linewidth=0.8, linestyle=':', alpha=0.7, zorder=4)
        ax.plot([cutoff, xb], [est, hi],
                color=neg_color, linewidth=0.8, linestyle=':', alpha=0.7, zorder=4)

def plot_res(rres, pres, Y, R, cutoff = 0, offset = 2.5, cap = 0.4, bins = False, stop = False, nbins = 10,):
    # Use the tighter of the two bandwidths for plotting range
    bw_neg = rres.bandwidth['-']
    bw_pos = rres.bandwidth['+']
    if stop:
        x1 = np.linspace(cutoff - bw_neg, cutoff - offset, 200)   # stop at neg bracket
        x2 = np.linspace(cutoff + offset, cutoff + bw_pos, 200)  # start at pos bracket
    elif not stop:
        x1 = np.linspace(cutoff - bw_neg, cutoff, 200)
        x2 = np.linspace(cutoff, cutoff + bw_pos, 200)

    fig, ax = plt.subplots()
    if bins:
        xb, yb = _binned_means(R, Y, cutoff, bw_neg, bw_pos, nbins=nbins)
        ax.scatter(xb, yb, s=25, edgecolors ='#aaaaaa', facecolors = 'none', zorder=0, alpha = 0.4)
    elif not bins:
        ax.scatter(R, Y, s = 5, c = '#f2f3f4', zorder = 0)
    ax.plot(x1, rres.predict(x1), color='#7393b3', label='RDD', linewidth=2, zorder = 1)
    ax.plot(x2, rres.predict(x2), color='#7393b3', linewidth=2, zorder = 1)
    ax.plot(x1, pres.predict(x1), color='#424952', label='PDD', linewidth=2, zorder = 1)
    ax.plot(x2, pres.predict(x2) + cap/1000, color='#424952', linewidth=2, zorder = 1)

    # Bandwidth marker lines
    ax.axvline(cutoff - bw_neg, color='#bbbbbb', linewidth=0.8, linestyle=':', zorder=2)
    ax.axvline(cutoff + bw_pos, color='#bbbbbb', linewidth=0.8, linestyle=':', zorder=2)

    # Pos brackets: both on right side, staggered
    _add_side_brackets(ax, rres, color='#7393b3', x_offset_pos=offset,  show_neg=False, cap = cap, cutoff = cutoff)
    _add_side_brackets(ax, pres, color='#424952', x_offset_pos=2 * offset,  show_neg=False, cap = cap, cutoff = cutoff)
    # Neg brackets: both on left side, staggered
    _add_side_brackets(ax, rres, color='#7393b3', x_offset_neg=-offset, show_pos=False, cap = cap, cutoff = cutoff)
    _add_side_brackets(ax, pres, color='#424952', x_offset_neg=-2 * offset, show_pos=False, cap = cap, cutoff = cutoff)

    ax.vlines(x = cutoff, ymin=np.min(Y), ymax=np.max(Y), color='#000000', alpha=0.3, linestyle=(0, (8, 8)))
    ax.legend(loc='upper left')
    ax.set_xlabel('r')
    ax.set_ylabel('$\\mathbb{E}\\left[h_{0}(r, W) \\mid R = r^{*} \\right]$')
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_xlim(cutoff - max(bw_neg, bw_pos) - offset, cutoff + max(bw_neg, bw_pos) + offset)
    return fig, ax


def plot_rdd(res, Y, R, cutoff = 0, offset = 2.5, cap = 0.4, bins = False, stop = False, nbins = 10,):
    bw_neg = res.bandwidth['-']
    bw_pos = res.bandwidth['+']
    if stop:
        x1 = np.linspace(cutoff - bw_neg, cutoff - offset, 200)   # stop at neg bracket
        x2 = np.linspace(cutoff + offset, cutoff + bw_pos, 200)  # start at pos bracket
    elif not stop:
        x1 = np.linspace(cutoff - bw_neg, cutoff, 200)
        x2 = np.linspace(cutoff, cutoff + bw_pos, 200)

    fig, ax = plt.subplots()
    if bins:
        xb, yb = _binned_means(R, Y, cutoff, bw_neg, bw_pos, nbins=nbins)
        ax.scatter(xb, yb, s=25, edgecolors ='#aaaaaa', facecolors = 'none', zorder=0, alpha = 0.4)
    elif not bins:
        ax.scatter(R, Y, s = 5, c = '#f2f3f4', zorder = 0)
    ax.plot(x1, res.predict(x1), color='#7393b3', label='RDD', linewidth=2, zorder = 1)
    ax.plot(x2, res.predict(x2), color='#7393b3', linewidth=2, zorder = 1)

    # Bandwidth marker lines
    ax.axvline(cutoff - bw_neg, color='#bbbbbb', linewidth=0.8, linestyle=':', zorder=2)
    ax.axvline(cutoff + bw_pos, color='#bbbbbb', linewidth=0.8, linestyle=':', zorder=2)

    _add_side_brackets(ax, res, color='#7393b3', x_offset_neg=-offset, x_offset_pos=offset, cap = cap, cutoff = cutoff)

    ax.vlines(x = cutoff, ymin=np.min(Y), ymax=np.max(Y), color='#000000', alpha=0.3, linestyle=(0, (8, 8)))
    ax.legend(loc='upper left')
    ax.set_xlabel('r')
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_xlim(cutoff - max(bw_neg, bw_pos) - offset, cutoff + max(bw_neg, bw_pos) + offset)
    return fig, ax
