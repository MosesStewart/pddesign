import torch, pandas as pd, numpy as np, sys, os, re
from tabulate import tabulate
sys.path.append('/'.join(re.split('/|\\\\', os.path.dirname( __file__ ))[0:-1]))
from simulation.sim_models import *
from rddesign.main import *

def main(nsims = 1000, band_nsims = 10, outdir = 'output/tables'):
    ns = [500, 2500, 10000]
    models = {'0': model_0, '1': model_1, '2': model_2, '3': model_3}
    TEs = {'0': 1, '1': 0.550595 - 0.443452, '2': 0.375062 - 3.590380, '3': 0}
    DGPs = {'no_confounding': sim_unbiased, 'confounding': sim_biased}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    label = '$\\tilde{\\mu}_{j}(\\cdot) = $'
    cols = ['Bias', 'Coverage', 'Length', '$h_{n, -}$', '$h_{n, +}$',
            'Bias\\vphantom{l}', 'Coverage\\vphantom{l}', 'Length\\vphantom{l}', '$h_{n, -}$\\vphantom{l}', '$h_{n, +}$\\vphantom{l}']

    for dgp in DGPs.keys():
        rows = []
        for n in ns:
            # header row of the chunk
            row = pd.DataFrame({label: f'n = {n}', **{col: '' for col in cols}}, index = [0])
            rows.append(row.set_index(label))
            for model in models.keys():
                band_pos_pdd, band_neg_pdd = [], []
                band_pos_rdd, band_neg_rdd = [], []
                reps, successes = 0, 0
                print(dgp, 'n = %d' % n, 'Model %s' % model)
                # average the data-driven bandwidths over the first band_nsims successful draws
                while successes < band_nsims:
                    Y, W, D, Z, U = DGPs[dgp](models[model], ndraws = n, seed = reps)
                    try:
                        design = pdd(Y, W, D, Z, cutoff = 0.0, device = 'cpu', kernel = 'triangle')
                        res_pdd = design.fit()

                        design = rdd(Y, D, cutoff = 0.0, device = 'cpu', kernel = 'triangle')
                        res_rdd = design.fit()
                    except:
                        res_pdd, res_rdd = Failure(), Failure()

                    if res_pdd.status == True and res_rdd.status == True:
                        successes += 1
                        band_pos_pdd.append(res_pdd.bandwidth['+'])
                        band_neg_pdd.append(res_pdd.bandwidth['-'])
                        band_pos_rdd.append(res_rdd.bandwidth['+'])
                        band_neg_rdd.append(res_rdd.bandwidth['-'])
                    reps += 1

                band_pdd = [np.mean(band_neg_pdd), np.mean(band_pos_pdd)]
                band_rdd = [np.mean(band_neg_rdd), np.mean(band_pos_rdd)]
                covered_pdd, length_pdd, est_pdd = [], [], []
                covered_rdd, length_rdd, est_rdd = [], [], []

                # coverage simulations at the fixed (averaged) bandwidths
                while successes < band_nsims + nsims:
                    Y, W, D, Z, U = DGPs[dgp](models[model], ndraws = n, seed = reps)
                    design = pdd(Y, W, D, Z, cutoff = 0.0, device = device, kernel = 'triangle', bandwidth = band_pdd)
                    res_pdd = design.fit()

                    design = rdd(Y, D, cutoff = 0.0, device = device, kernel = 'triangle', bandwidth = band_rdd)
                    res_rdd = design.fit()
                    if res_pdd.status == True and res_rdd.status == True:
                        successes += 1
                        covered_pdd.append(1 if TEs[model] >= res_pdd.left_ci and TEs[model] <= res_pdd.right_ci else 0)
                        covered_rdd.append(1 if TEs[model] >= res_rdd.left_ci and TEs[model] <= res_rdd.right_ci else 0)
                        length_pdd.append(res_pdd.right_ci - res_pdd.left_ci)
                        length_rdd.append(res_rdd.right_ci - res_rdd.left_ci)
                        est_pdd.append(res_pdd.est)
                        est_rdd.append(res_rdd.est)
                    reps += 1

                vals = [np.median(est_pdd) - TEs[model], 100 * np.mean(covered_pdd), np.median(length_pdd), band_pdd[0], band_pdd[1],
                        np.median(est_rdd) - TEs[model], 100 * np.mean(covered_rdd), np.median(length_rdd), band_rdd[0], band_rdd[1]]
                row = pd.DataFrame({label: '$\\tilde{\\mu}_{%s}(\\cdot)$\\vphantom{%d}' % (model, n), **dict(zip(cols, vals))}, index = [0])
                rows.append(row.set_index(label))

        df_res = pd.concat(rows, axis = 0)
        df_res = df_res.apply(pd.to_numeric, errors="coerce").astype("float64")
        df_res = df_res.round(2)
        table = '\\renewcommand{\\arraystretch}{1.5}\n' + '\\begin{table}[H]\n' + \
                    '\\begin{center}\n' + '<insert caption>\n' + \
                    tabulate(df_res, headers = 'keys', tablefmt="latex_raw") + \
                    '\n\\end{center}\n' + '\\medskip\n' + '\\end{table}\n'
        table = table.replace('\\begin{tabular}{lrrrrrrrrrr}', '\\begin{tabular}{l@{\\hskip 1em}c@{\\hskip 1em}c@{\\hskip 1em}c@{\\hskip 1em}c@{\\hskip 1em}' +\
                                'c@{\\hskip 1em}c@{\\hskip 1em}c@{\\hskip 1em}c@{\\hskip 1em}c@{\\hskip 1em}c}\n\\toprule\n' +\
                                '& \\multicolumn{5}{c}{PDD} & \\multicolumn{5}{c}{RDD} \\\\[-0.25em] \n' +\
                                '\\cmidrule(r{2em}){2-6} \\cmidrule(r){7-11} & \\\\[-1.75em]')
        table = table.replace('nan', '')
        os.makedirs(outdir, exist_ok = True)
        file = open(f'{outdir}/{dgp}.tex', 'w')
        file.write(table)
        file.close()

class Failure():
    def __init__(self):
        self.status = False

if __name__ == '__main__':
    main()
