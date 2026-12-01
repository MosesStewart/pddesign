"""
Freeder, de Benedictis-Kessner & Bernhard, "Alphabet Soup: Randomized Ballot Order and the
Representation of Marginalized Candidates" -- candidate x election panel.

Inputs
    src/raw/freeder_2026/ceda_replication.rds   the paper's analysis file (CEDA, 1995-2021):
        one row per candidate x race with ballot_order and new_voteshare, but no candidate
        names or ids.
    src/raw/bernhard_2021/ceda_processed.csv    de Benedictis-Kessner & Bernhard's processed
        CEDA file (1995-2018, no 2001 elections, single-county races only), which has the
        candidate names needed to follow a candidate across elections.

Each Freeder row is linked to its Bernhard row within the same race (race id without the
Full/Short term tag) by vote share: Freeder's new_voteshare equals Bernhard's votes / totvotes.
99.9% of Freeder rows in races that also appear in Bernhard are linked.  A candidate is
identified by county + office + last name + first given name (upper case, letters only).

An "office" is a seat: county + jurisdiction + the paper's office category (office2, or the raw
office name if office2 is missing) + area (district), upper-cased because CEDA's labels switch to
title case from 2011.  Full- and short-term races for a seat are the same office.
For a candidate i in an election for office o on date t:
    t - 1 / t + 1 : the date of i's own previous / next run for office o, whatever the calendar gap
                    (local seats are often staggered, so i need not run in every election for o).

For each observation (candidate i, election t) the output has
    ballot_order : (1) i's position on the ballot in t
    vs           : (2) i's vote share in t (new_voteshare, votes / total votes incl. write-ins)
    vs_rival     : (3) highest vote share among the other candidates in i's race in t
    vs_prev      : (4) i's vote share in t - 1
    vs_rival_prev: (5) highest vote share among the other candidates in i's race in t - 1
    vs_next      : (6) i's vote share in t + 1
    vs_rival_next: (7) highest vote share among the other candidates in i's race in t + 1
A rival vote share is 0 if the candidate ran unopposed.

Sample: candidates in contested races (n_cands > 1, as in the paper) with a known ballot
position who ran for the same office both before and after t.  Runs can only be observed where
candidate names exist (not in 2001, 2019-2021, or multi-county races, which are absent from the
Bernhard file).  So that an unobserved run is never skipped over, an observation is dropped if the
office held such an unnamed race between t and i's previous or next observed run.
"""
import os
import numpy as np, pandas as pd, pyreadr

FREEDER_FILE = 'src/raw/freeder_2026/ceda_replication.rds'
BERNHARD_FILE = 'src/raw/bernhard_2021/ceda_processed.csv'
OUT_DIR = 'output/derived/freeder'

RACE_SUFFIX = r'_(Full|Short|NA|Full/Short)_(\d{4}-\d\d-\d\d)$'   # term tag + date in new_raceid


def main():
    f = load_freeder(FREEDER_FILE)
    b = load_bernhard(BERNHARD_FILE)
    f = add_candidate_ids(f, b)
    f = add_rival_share(f)
    df = add_adjacent_elections(f)
    df_out = transform_data(df)
    os.makedirs(OUT_DIR, exist_ok=True)
    df_out.to_csv(f'{OUT_DIR}/clean_data.csv', index=False)


def load_freeder(path: str) -> pd.DataFrame:
    f = pyreadr.read_r(path)[None].reset_index(drop=True)
    parts = f['new_raceid'].str.extract(RACE_SUFFIX)
    f['term'], f['date'] = parts[0], pd.to_datetime(parts[1])
    f['race_key'] = f['new_raceid'].str.replace(RACE_SUFFIX, r'_\2', regex=True)   # Bernhard's race id

    # Office (seat) key. The raw labels switch to title case from 2011 and the same seat is
    # recorded under different office names across years ("BOARD MEMBER" vs "SCHOOL BOARD
    # MEMBER"), so use upper-case place + the paper's office category (office2) + district.
    p = f['new_raceid'].str.rsplit('_', n=4, expand=True)           # county_place, office, area, term, date
    cp = p[0].str.split('_', n=1, expand=True)                       # county, place
    norm = lambda s: s.str.upper().str.replace(r'[^A-Z0-9]', '', regex=True)
    office_type = f['office2'].fillna(p[1].str.upper())
    f['office'] = norm(cp[0]) + '|' + norm(cp[1]) + '|' + office_type + '|' + norm(p[2])
    return f


def load_bernhard(path: str) -> pd.DataFrame:
    b = pd.read_csv(path, low_memory=False,
                    usecols=['new_raceid', 'term', 'last', 'first', 'incumb', 'votes', 'totvotes'])
    b = b.rename(columns={'new_raceid': 'race_key'})
    b['term'] = b['term'].fillna('NA')
    b['vs_link'] = b['votes'] / b['totvotes']            # = Freeder's new_voteshare
    return b


def _clean_name(s: pd.Series) -> pd.Series:
    return s.fillna('').astype(str).str.upper().str.replace(r'[^A-Z]', '', regex=True)


def add_candidate_ids(f: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    # Link rows within a race on (term, vote share); ties are paired in order, incumbents first
    keys = ['race_key', 'term', 'vs_r']
    f = f.assign(vs_r=f['new_voteshare'].round(6), row=np.arange(len(f)))
    b = b.assign(vs_r=b['vs_link'].round(6))
    b = b.loc[np.isfinite(b['vs_r'])]                     # a few races report 0 total votes
    f = f.sort_values(keys + ['incumb'], ascending=[True, True, True, False], kind='stable')
    b = b.sort_values(keys + ['incumb'], ascending=[True, True, True, False], kind='stable')
    f['k'] = f.groupby(keys).cumcount()
    b['k'] = b.groupby(keys).cumcount()
    b = b.rename(columns={'last': 'name_last', 'first': 'name_first'})   # Freeder has its own `first`
    f = f.merge(b[keys + ['k', 'name_last', 'name_first']], on=keys + ['k'], how='left', validate='1:1')

    first_given = f['name_first'].fillna('').astype(str).str.split().str[0]
    named = f['name_last'].notna()
    f['cand_id'] = np.where(named, f['office'] + '|' + _clean_name(f['name_last']) + '|'
                            + _clean_name(first_given), None)
    print(f"Linked {named.sum()} of {len(f)} Freeder rows to a named candidate")
    return f.sort_values('row').drop(columns=['vs_r', 'k', 'row']).reset_index(drop=True)


def add_rival_share(f: pd.DataFrame) -> pd.DataFrame:
    # Highest vote share among the *other* candidates in the same race (0 if unopposed)
    vs = f['new_voteshare']
    g = vs.groupby(f['new_raceid'])
    top1 = g.transform('max')
    n_top = (vs == top1).groupby(f['new_raceid']).transform('sum')
    top2 = vs.where(vs < top1).groupby(f['new_raceid']).transform('max')
    rival = np.where((vs == top1) & (n_top == 1), top2, top1)
    rival = np.where(g.transform('size') == 1, 0.0, rival)
    f['vs_rival'] = np.where(np.isnan(rival), 0.0, rival)   # winner whose rivals all got 0 share
    return f


def add_adjacent_elections(f: pd.DataFrame) -> pd.DataFrame:
    # Drop the rare ambiguous cases where the same candidate id appears more than once on a date
    # (e.g. in both the full- and short-term race for a seat)
    dup = f['cand_id'].notna() & f.duplicated(['cand_id', 'date'], keep=False)
    print(f"Dropping {dup.sum()} rows whose candidate id appears more than once on an election date")
    f = f.loc[~dup].reset_index(drop=True)

    # The candidate's own previous / next run for the same office (cand_id includes the office)
    res = f.loc[f['cand_id'].notna(), ['cand_id', 'date', 'new_voteshare', 'vs_rival']]
    res = res.sort_values(['cand_id', 'date'])
    for side, step in [('prev', 1), ('next', -1)]:
        sh = res.groupby('cand_id')[['date', 'new_voteshare', 'vs_rival']].shift(step)
        res[f'date_{side}'], res[f'vs_{side}'], res[f'vs_rival_{side}'] = (
            sh['date'], sh['new_voteshare'], sh['vs_rival'])

    # A run is invisible if it was in a race without candidate names (2001, 2019-2021, multi-county
    # races), so the previous / next run is only known if the office held no such race in between
    od = f[['office', 'date']].assign(unnamed=f['cand_id'].isna())
    od = od.groupby(['office', 'date'], as_index=False)['unnamed'].max().sort_values(['office', 'date'])
    od['cum_unnamed'] = od.groupby('office')['unnamed'].cumsum()      # unnamed dates up to and incl. date
    cum = od.set_index(['office', 'date'])['cum_unnamed']
    office = res['cand_id'].str.rsplit('|', n=2).str[0]
    unnamed_at = od.set_index(['office', 'date'])['unnamed']
    cum_t = cum.reindex(pd.MultiIndex.from_arrays([office, res['date']])).to_numpy()
    flag_t = unnamed_at.reindex(pd.MultiIndex.from_arrays([office, res['date']])).to_numpy()
    for side in ['prev', 'next']:
        cum_s = cum.reindex(pd.MultiIndex.from_arrays([office, res[f'date_{side}']])).to_numpy()
        flag_s = unnamed_at.reindex(pd.MultiIndex.from_arrays([office, res[f'date_{side}']])).to_numpy()
        if side == 'prev':     # unnamed dates strictly between date_prev and date
            between = (cum_t - flag_t) - cum_s
        else:                  # unnamed dates strictly between date and date_next
            between = (cum_s - flag_s) - cum_t
        unknown = np.nan_to_num(between.astype(float), nan=0) > 0   # NaN: no observed run on this side
        res.loc[unknown, [f'date_{side}', f'vs_{side}', f'vs_rival_{side}']] = np.nan
        res[f'unknown_{side}'] = unknown
    print(f"Previous run unverifiable for {res['unknown_prev'].sum()} rows, "
          f"next run for {res['unknown_next'].sum()} (unnamed race for the office in between)")

    cols = ['date_prev', 'vs_prev', 'vs_rival_prev', 'date_next', 'vs_next', 'vs_rival_next']
    return f.merge(res[['cand_id', 'date'] + cols], on=['cand_id', 'date'], how='left')


def transform_data(f: pd.DataFrame) -> pd.DataFrame:
    keep = (f['cand_id'].notna() & (f['n_cands'] > 1) & f['ballot_order'].notna()
            & f['vs_prev'].notna() & f['vs_next'].notna())
    df = f.loc[keep]
    df_out = pd.DataFrame({
        'cand_id':       pd.factorize(df['cand_id'])[0] + 1,   # candidate (within office) id
        'new_raceid':    df['new_raceid'].values,              # race in election t (paper's cluster)
        'office':        df['office'].values,
        'date':          df['date'].dt.strftime('%Y-%m-%d').values,
        'year':          df['year'].astype(int).values,
        'co':            df['co'].astype(int).values,
        'office2':       df['office2'].values,
        'n_cands':       df['n_cands'].astype(int).values,
        'incumb':        df['incumb'].values,
        'ballot_order':  df['ballot_order'].astype(int).values,   # (1)
        'vs':            df['new_voteshare'].values,              # (2)
        'vs_rival':      df['vs_rival'].values,                   # (3)
        'vs_prev':       df['vs_prev'].values,                    # (4)
        'vs_rival_prev': df['vs_rival_prev'].values,              # (5)
        'vs_next':       df['vs_next'].values,                    # (6)
        'vs_rival_next': df['vs_rival_next'].values,              # (7)
    })
    return df_out.sort_values(['office', 'date', 'ballot_order']).reset_index(drop=True)


if __name__ == '__main__':
    main()
