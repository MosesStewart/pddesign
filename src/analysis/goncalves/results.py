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
    indir, outdir = 'output/derived/goncalves', 'output/analysis/goncalves'

    dfin = pd.read_csv(f'{indir}/clean_data.csv', nrows = NROWS)
    Y, R = np.where(dfin.loc[:, 'cite_post'].values > 0, 1, 0), dfin.loc[:, 'speed_over']
    Z, W = dfin.loc[:, 'hf_share'].values, dfin.loc[:, 'cite_pre'].values

    with open(f'{outdir}/results.txt', 'w') as txt_res:
        # Placebo outcome
        model = rdd(np.where(W > 0, 1, 0), R, cutoff = 9.5, bandwidth = [5, 5])
        res_rdd = model.fit()
        txt_res.write('\n------------ RDD Placebo Outcome --------------')
        txt_res.write(str(res_rdd))
        
        fig, ax = plot_rdd(res_rdd, W, R, cutoff = 9.5, offset = 0.1, cap = 0.03)
        ax.set_ylim(0.15, 0.6)
        fig.savefig(f'{outdir}/w_rdd_res.pdf', transparent = True, bbox_inches="tight")
        plt.close()

        # True analysis
        model = pdd(Y, W, R, Z, cutoff = 9.5)
        res_pdd = model.fit()
        txt_res.write('\n------------ IV Outcome --------------')
        txt_res.write(str(res_pdd))
        txt_res.write(f'Gamma: {res_pdd.gamma.item():.2f}\n')

        model = rdd(Y, R, bandwidth = [res_pdd.bandwidth['-'], res_pdd.bandwidth['+']], cutoff = 9.5)
        res_rdd = model.fit()
        txt_res.write('\n------------ RDD Outcome --------------')
        txt_res.write(str(res_rdd))

        fig, ax = plot_res(res_rdd, res_pdd, Y, R, cutoff = 9.5, offset = 0.4, cap = 0.15)
        ax.set_ylim(0.15, 0.6)
        fig.savefig(f'{outdir}/iv_pdd_res.pdf', transparent = True, bbox_inches="tight")
        plt.close()

if __name__ == '__main__': 
    main()