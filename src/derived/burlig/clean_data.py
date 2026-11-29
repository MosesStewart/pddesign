import os
import numpy as np, pandas as pd
"""
Burlig & Preonas, "Out of the Darkness and into the Light? Development Effects of
Rural Electrification" -- village-level RD sample.

Reads the authors' cleaned village panel (data/panel datasets/panel_dataset_full.dta,
built by code/merge/merge_full_dataset.do) and keeps the sample used in their
preferred first-stage RD (code/analyze/RDROBUST_fs_vdelec.do, spec 1.1, i.e. table 2):

    single-habitation villages (sing_h, sample_h) in 10th-Plan RGGVY districts
    (vplan4 < 11) in states with reliable shapefiles (corr_state), in the nightlights
    sample, with non-zero 2001 & 2011 populations, excluding Kerala (st_code 32),
    villages whose habitation populations are not within 20% of the census population
    (pop_mismatch20), and brightness outliers (|projected 2011 - 2001 brightness| >= 20).

No bandwidth restriction is imposed here; as in the paper, rdrobust chooses it.

For each village it extracts:
    dom_01      : (1) dummy for domestic power access in the 2001 Village Directory
                  (vd_pwr_d_dom_01; set to 1 if the village had power for all uses,
                  0 if it had no power for any use, see merge_census_panel.do)
    com_11      : (2) dummy for commercial power access in the 2011 Village Directory
                  (vdp_pwr_d_com_11), the outcome in table 2, column 3
    lights_2004 : (3) 2004 maximum nighttime brightness over the village polygon
                  (lights_max2004, DMSP 0-63 scale), one of the RD's pre-period controls
    pop_01      : (4) 2001 Census (PCA) village population, the RD running variable (tot_p)
"""

IN_FILE = 'src/raw/burlig_2023/data/panel datasets/panel_dataset_full.dta'
OUT_DIR = 'output/derived/burlig'

ID_COLS = ['pca01_id', 'st_code', 'dt_code', 'bk_code', 'vi_code', 'stdt']
SAMPLE_COLS = ['vplan4', 'corr_state', 'sample', 'sample_h', 'sing_h', 'pop_non_zero',
               'pop_mismatch20', 'lights_max2011_hat', 'lights_max2001_hat']
VAR_COLS = ['vd_pwr_d_dom_01', 'vdp_pwr_d_com_11', 'lights_max2004', 'tot_p']


def main():
    df = load_panel(IN_FILE, ID_COLS + SAMPLE_COLS + VAR_COLS)
    df = keep_rd_sample(df)
    df_out = drop_nonfinite(transform_data(df))
    os.makedirs(OUT_DIR, exist_ok=True)
    df_out.to_csv(f'{OUT_DIR}/clean_data.csv', index=False)


def load_panel(path: str, cols: list, chunksize: int = 100_000) -> pd.DataFrame:
    # The .dta is ~2.3 GB with ~940 variables, so read it in chunks and keep only what we need
    chunks = []
    with pd.read_stata(path, columns=cols, convert_categoricals=False,
                       iterator=True, chunksize=chunksize) as reader:
        for chunk in reader:
            chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


def keep_rd_sample(df: pd.DataFrame) -> pd.DataFrame:
    # Comparisons with NaN are False, matching Stata (missing > any number, != 0, != 1),
    # except `vplan4 < 11`, where Stata also treats missing as excluded.
    in_fs_sample = ((df['vplan4'] < 11) & (df['corr_state'] == 1) & (df['sample'] == 1)
                    & (df['sample_h'] == 1) & (df['sing_h'] == 1) & (df['pop_non_zero'] == 1))
    lights_diff = (df['lights_max2011_hat'] - df['lights_max2001_hat']).abs()
    keep = (in_fs_sample & (df['st_code'] != 32)          # Kerala: only 3 villages
            & (df['pop_mismatch20'] == 0) & (lights_diff < 20))
    return df.loc[keep].reset_index(drop=True)


def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    df_out = pd.DataFrame({
        'pca01_id':    df['pca01_id'].values.astype(int),   # 2001 PCA village id
        'st_code':     df['st_code'].values.astype(int),    # 2001 state code (state FEs in the paper)
        'dt_code':     df['dt_code'].values.astype(int),    # 2001 district code
        'vi_code':     df['vi_code'].values.astype(int),    # 2001 village code
        'dom_01':      df['vd_pwr_d_dom_01'].values,         # (1) domestic power access, 2001
        'com_11':      df['vdp_pwr_d_com_11'].values,        # (2) commercial power access, 2011
        'lights_2004': df['lights_max2004'].values,          # (3) max nighttime brightness, 2004
        'pop_01':      df['tot_p'].values.astype(int),       # (4) 2001 population (running variable)
    })
    return df_out.sort_values(['st_code', 'dt_code', 'vi_code']).reset_index(drop=True)


def drop_nonfinite(df: pd.DataFrame, cols=('dom_01', 'com_11', 'lights_2004', 'pop_01')) -> pd.DataFrame:
    # Keep villages with finite values of all four analysis variables (dom_01 is missing for
    # ~500 villages and com_11 for ~15 in the authors' panel)
    finite = np.isfinite(df.loc[:, list(cols)].to_numpy(dtype=float)).all(axis=1)
    print(f'Dropping {(~finite).sum()} of {len(df)} villages with a missing or infinite value')
    return df.loc[finite].reset_index(drop=True)


if __name__ == '__main__':
    main()
