import numpy as np, pandas as pd, matplotlib.pyplot as plt, sys, os, re
sys.path.append('/'.join(re.split('/|\\\\', os.path.dirname( __file__ ))[0:-2]))
from rddesign.main import *
from figures.plots import *

NROWS = None
TINY_SIZE = 14
SMALL_SIZE = 16
MEDIUM_SIZE = 18
BIGGER_SIZE = 20

plt.rc('font', size=TINY_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE + 2)  # fontsize of the figure title
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
})

def main():
    indir, outdir = 'output/derived/freeder', 'output/analysis/freeder'

    dfin = pd.read_csv(f'{indir}/clean_data.csv', nrows = NROWS)
    Y = dfin.loc[:, 'vs_next'].values - dfin.loc[:, 'vs_rival_next'].values
    Y = np.where(Y > 0, 1, 0)
    R = dfin.loc[:, 'vs'].values - dfin.loc[:, 'vs_rival'].values
    Z = dfin.loc[:, 'ballot_order'].values - np.mean(dfin.loc[:, 'ballot_order'].values)
    W = dfin.loc[:, 'vs_prev'].values - dfin.loc[:, 'vs_rival_prev'].values

    with open(f'{outdir}/results.txt', 'w') as txt_res:
        # Placebo outcome
        model = rdd(np.where(W > 0, 1, 0), R, cutoff = 0)
        res_rdd = model.fit()
        txt_res.write('\n------------ RDD Placebo Outcome --------------')
        txt_res.write(str(res_rdd))
        
        fig, ax = plot_rdd(res_rdd, np.where(W > 0, 1, 0), R, cutoff = 0, offset = 0.02, cap = 0.005, bins = True)
        ax.set_ylim(0, 1)
        fig.savefig(f'{outdir}/w_rdd_res.pdf', transparent = True, bbox_inches="tight")
        plt.close()

        # True analysis
        model = pdd(Y, W, R, Z, cutoff = 0, bandwidth = [0.10, 0.15])
        res_pdd = model.fit()
        txt_res.write('\n------------ IV Outcome --------------')
        txt_res.write(str(res_pdd))

        model = rdd(Y, R, bandwidth = [res_pdd.bandwidth['-'], res_pdd.bandwidth['+']], cutoff = 0)
        res_rdd = model.fit()
        txt_res.write('\n------------ RDD Outcome --------------')
        txt_res.write(str(res_rdd))

        fig, ax = plot_res(res_rdd, res_pdd, Y, R, cutoff = 0, offset = 0.006, cap = 0.002, bins = True)
        ax.set_ylim(0, 1)
        fig.savefig(f'{outdir}/iv_pdd_res.pdf', transparent = True, bbox_inches="tight")
        plt.close()

if __name__ == '__main__': 
    main()