import pandas as pd, numpy as np, sys, os, re
from matplotlib import pyplot as plt
sys.path.append('/'.join(re.split('/|\\\\', os.path.dirname( __file__ ))[0:-1]))
from rddesign.main import *
from simulation.sim_models import *
from figures.plots import *

SMALL_SIZE = 14
MEDIUM_SIZE = 16
BIGGER_SIZE = 18

plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
})

def main():
    outdir = "C:/Users/moses/Downloads"
    cutoff = 0.0
    Y, W, D, Z, U = sim_biased(model_0, ndraws = 1000, seed = 1)

    model = rdd(Y, D, cutoff = cutoff, device = 'cuda', kernel = 'triangle')#, bandwidth = [0.50, 0.50])
    res_rdd = model.fit()
    print(res_rdd)

    model = pdd(Y, W, D, Z, cutoff = cutoff, device = 'cuda', kernel = 'triangle')#, bandwidth = [0.50, 0.50])
    res_pdd = model.fit()
    print(res_pdd)

    fig, ax = plot_res(res_rdd, res_pdd, Y, D, cutoff = cutoff, offset = 0.03, cap = 0.01, stop = True)
    # overlay the true conditional mean model_0, which the shared plot_res does not draw, and list it first in the legend
    # (the left segment stops just short of the cutoff, since model_0(cutoff) takes the right-side value)
    x1 = np.linspace(-1, cutoff - 1e-9, 200)
    x2 = np.linspace(cutoff, 1, 200)
    ax.plot(x1, model_0(x1), color = "#1a9c6f", label = 'True', linewidth = 2, zorder = 0.5)
    ax.plot(x2, model_0(x2), color = "#1a9c6f", linewidth = 2, zorder = 0.5)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index('True')] + [k for k, l in enumerate(labels) if l != 'True']
    ax.legend([handles[k] for k in order], [labels[k] for k in order], loc = 'upper left')
    ax.set_ylabel('Y')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.35, 1.35)
    fig.savefig(f'{outdir}/linear_example.pdf', transparent = True, bbox_inches="tight")

if __name__ == '__main__':
    main()
