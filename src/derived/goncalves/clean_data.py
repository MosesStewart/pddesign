"""
Goncalves & Mello, "Police Discretion and Public Safety" -- main analysis sample.

Python port of the parts of the authors' data-construction pipeline
(src/raw/goncalves_2025/code/data_construct/*.do) that are needed to build the
main IV sample (data/out/4-main.dta, restricted to reghdfe's e(sample) as in
code/iv_analysis/03-iv_tables.do) and, for each stop i in that sample:

    hf_share   : arresting officer's leave-one-out share of speeding stops given
                 the high ("harsh") fine, i.e. speeddiff >= 10 among stops with
                 speeddiff >= 9.  This is the paper's instrument Z (12-build_main.do).
    speed_over : recorded speed minus posted speed limit (rounded to nearest 5),
                 i.e. `speeddiff` (01-process_citation.do).
    cite_pre   : number of traffic citations (any agency, UTC data) issued to the
                 driver 2-365 days BEFORE the stop.
    cite_post  : number of traffic citations issued to the driver 2-365 days AFTER
                 the stop.

The citation windows follow 10-build_stopsfhp.do exactly (1 < |date gap| <= 365),
but the paper's `cite_py1` / `cite_ny1` are 0/1 indicators (collapse (max)); here
they are counts (cite_pre > 0 recovers cite_py1, cite_post > 0 recovers cite_ny1).

Known deviations from the Stata pipeline (all affect very few observations):
  * 10-build_stopsfhp.do imputes the patrol shift of stops with a missing hour by
    random draw (Stata seed 6615230).  The same imputation probabilities are used
    here, but Stata's RNG stream cannot be reproduced, so the shift (and hence the
    location-time FE cell / singleton status) of those stops can differ.
  * reghdfe's e(sample) also drops observations with a missing control.  All
    controls are mean-imputed except log zip income (missing if a zip-year's
    average AGI <= 0); that edge case is not replicated since the driver
    covariates are not built here.
  * The handful of malformed raw lines (a stray '|' inside a text field, a few per
    million lines) are skipped rather than parsed with shifted columns.
"""
import csv, os, warnings
import numpy as np, pandas as pd

RAW_DIR = 'src/raw/goncalves_2025/data/raw'
OUT_DIR = 'output/derived/goncalves'

UTC_YEARS = range(2005, 2019)       # 01-process_citation.do
TCATS_YEARS = range(2005, 2018)     # 02-process_court.do
FYEAR, LYEAR, MINSTOPS = 2007, 2016, 50   # 12-build_main.do
SPEEDING_CODE = 575

# UTC column positions (0-based; Stata's v{k} is column k-1)
UTC_COLS = {
    'CitationNumber': 0, 'CountyNum': 2, 'IssueAgencyType': 5, 'OffenseDate': 9,
    'OffenseTime': 10, 'OffenseTimeAMPM': 11, 'DLnumber': 26, 'DLstate': 27,
    'CompanionCitation': 40, 'ActualSpeed': 49, 'PostedSpeed': 50, 'Viol_Code': 71,
    'Crash': 76, 'PropertyDamage': 77, 'Injury': 79, 'SeriousInjury': 80, 'FatalInjury': 81,
    'OfficerFirst': 97, 'OfficerMiddle': 98, 'OfficerLast': 99, 'BAL08': 103,
}
# Violation flag columns that are collapsed into Viol_Other (v54-v60, v62-v70, v128-v131)
VIOL_FLAG_COLS = list(range(53, 60)) + list(range(61, 70)) + list(range(127, 131))
CRASH_COLS = ['Crash', 'PropertyDamage', 'Injury', 'SeriousInjury', 'FatalInjury', 'BAL08']

STATA_EPOCH = pd.Timestamp('1960-01-01')


def main():
    check_inputs(RAW_DIR)
    allc, fhp = load_citations(RAW_DIR, UTC_YEARS)
    fhp = add_companion_stop(allc, fhp)
    fhp = add_companion_court(RAW_DIR, TCATS_YEARS, fhp)
    fhp = fhp.merge(match_officers(RAW_DIR, fhp), on=['citationnumber', 'countynum'], how='left')
    fhp = add_stop_info(fhp)
    df = build_main_sample(fhp)
    df = add_citation_history(allc, df)
    df_out = transform_data(df)
    os.makedirs(OUT_DIR, exist_ok=True)
    df_out.to_csv(f'{OUT_DIR}/clean_data.csv', index=False)


def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    dates = STATA_EPOCH + pd.to_timedelta(df.loc[:, 'offensedate'].values, unit='D')
    df_out = pd.DataFrame({
        'citationnumber': df.loc[:, 'citationnumber'].values,   # citation id (unique with countynum)
        'countynum':      df.loc[:, 'countynum'].values.astype(int),
        'officerid':      df.loc[:, 'officerid'].values.astype(int),   # FDLE person_nbr
        'driverid':       pd.factorize(df.loc[:, 'dlnumber'])[0] + 1,  # anonymized driver id
        'offensedate':    dates.strftime('%Y-%m-%d'),
        'totfe':          df.loc[:, 'totfe'].values,          # location-time FE cell absorbed in main spec
        'hf_share':       df.loc[:, 'Z'].values,              # (1) officer leave-out high-fine share
        'speed_over':     df.loc[:, 'speeddiff'].values,      # (2) MPH over posted limit
        'cite_pre':       df.loc[:, 'cite_pre'].values,       # (3) citations 2-365 days before
        'cite_post':      df.loc[:, 'cite_post'].values,      # (4) citations 2-365 days after
    })
    return df_out.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# 01-process_citation.do: read UTC citations
# ----------------------------------------------------------------------------------------------
def check_inputs(raw: str):
    files = [f'{raw}/UTC/citation_{y}.txt' for y in UTC_YEARS]
    files += [f'{raw}/TCATS/goncalves_{y}.txt' for y in TCATS_YEARS]
    files += [f'{raw}/FDLE/{f}.xlsx' for f in ['agencies', 'employment', 'person_data']]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError('Missing raw files:\n  ' + '\n  '.join(missing))


def _strip(s: pd.Series) -> pd.Series:
    return s.str.strip(' ')                                   # Stata trim() only strips spaces


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(_strip(s), errors='coerce')         # Stata destring, force


def _flag(s: pd.Series) -> np.ndarray:
    s = _strip(s)
    return ((s == 'Y') | (s == '1')).values


def _stata_date(s: pd.Series) -> np.ndarray:
    d = pd.to_datetime(_strip(s), format='%m/%d/%Y', errors='coerce')
    return ((d - STATA_EPOCH) / pd.Timedelta(days=1)).values  # days since 1960-01-01, NaN if missing


def load_citations(raw: str, years) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (allc, fhp): `allc` holds every citation (all agencies) with the fields needed for
    same-hour companion stops and offending histories; `fhp` holds FHP-issued citations with
    the stop-level detail.  Citation x county numbers appearing more than once are dropped."""
    usecols = sorted(set(UTC_COLS.values()) | set(VIOL_FLAG_COLS))
    allc_parts, fhp_parts = [], []
    for y in years:
        reader = pd.read_csv(f'{raw}/UTC/citation_{y}.txt', sep='|', header=None, usecols=usecols,
                             dtype=str, quoting=csv.QUOTE_NONE, na_filter=False, encoding='latin-1',
                             chunksize=2_000_000, on_bad_lines='skip')
        for chunk in reader:
            a, f = _process_utc_chunk(chunk.fillna(''))
            allc_parts.append(a)
            fhp_parts.append(f)
        print(f'read UTC {y}')
    allc = pd.concat(allc_parts, ignore_index=True)
    fhp = pd.concat(fhp_parts, ignore_index=True)

    # drop ~350 obs with duplicate citation x county numbers (all copies)
    dup = allc.duplicated(['citationnumber', 'countynum'], keep=False)
    dupkeys = allc.loc[dup, ['citationnumber', 'countynum']].drop_duplicates()
    allc = allc.loc[~dup].reset_index(drop=True)
    fhp = fhp.merge(dupkeys, on=['citationnumber', 'countynum'], how='left', indicator=True)
    fhp = fhp.loc[fhp['_merge'] == 'left_only'].drop(columns='_merge').reset_index(drop=True)
    return allc, fhp


def _process_utc_chunk(c: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    col = lambda name: c[UTC_COLS[name]]

    hour = pd.to_numeric(col('OffenseTime').str[:2], errors='coerce').values
    ampm = col('OffenseTimeAMPM').values
    am = np.where(ampm == 'A', 1.0, np.where(ampm == 'P', 0.0, np.nan))
    hour = np.where(am == 0, hour + 12, hour)                 # 10-build_stopsfhp.do, before FHP cut

    allc = pd.DataFrame({
        'citationnumber': _strip(col('CitationNumber')).str.upper().values,
        'countynum':      _num(col('CountyNum')).values,
        'issueagency':    _num(col('IssueAgencyType')).values,
        'date':           _stata_date(col('OffenseDate')),
        'hour':           hour,
        'dlstate':        _strip(col('DLstate')).str.upper().values,
        'dlnumber':       _strip(col('DLnumber').str[:15]).str.upper().values,
    })

    is_fhp = allc['issueagency'].values == 1
    cf = c.loc[is_fhp]
    colf = lambda name: cf[UTC_COLS[name]]
    actual = _num(colf('ActualSpeed')).values
    posted = np.floor(_num(colf('PostedSpeed')).values / 5 + 0.5) * 5   # round(PostedSpeed, 5)
    viol_other = np.zeros(len(cf), dtype=bool)
    for k in VIOL_FLAG_COLS:
        viol_other |= _flag(cf[k])
    crash = np.zeros(len(cf), dtype=bool)
    for name in CRASH_COLS:
        crash |= _flag(colf(name))

    fhp = allc.loc[is_fhp].reset_index(drop=True)
    fhp['am'] = am[is_fhp]
    fhp['viol_code'] = _num(colf('Viol_Code')).values
    fhp['postedspeed'] = posted
    fhp['speeddiff'] = actual - posted
    fhp['crash'] = crash
    fhp['companion1'] = _flag(colf('CompanionCitation')) | viol_other
    for name in ['OfficerFirst', 'OfficerMiddle', 'OfficerLast']:
        fhp[name] = colf(name).values
    return allc, fhp


# ----------------------------------------------------------------------------------------------
# 10-build_stopsfhp.do: companion violations
# ----------------------------------------------------------------------------------------------
def add_companion_stop(allc: pd.DataFrame, fhp: pd.DataFrame) -> pd.DataFrame:
    """companion2: another citation (any agency) to the same DL in the same date-hour."""
    keys = ['dlstate', 'dlnumber', 'date', 'hour']
    n = allc.groupby(keys, dropna=False, sort=False)['citationnumber'].transform('size')
    valid = (allc['dlstate'] != '') & (allc['dlnumber'] != '') & allc['date'].notna() & allc['hour'].notna()
    other = allc.loc[(n > 1) & valid, ['citationnumber', 'countynum']].assign(companion2=True)
    fhp = fhp.merge(other, on=['citationnumber', 'countynum'], how='left')
    fhp['companion2'] = fhp['companion2'].eq(True)
    return fhp


def add_companion_court(raw: str, years, fhp: pd.DataFrame) -> pd.DataFrame:
    """companion3: a TCATS court record for the citation with a different violation code."""
    keys = fhp.loc[:, ['citationnumber', 'countynum', 'viol_code']]
    flagged = []
    for y in years:
        court = pd.read_csv(f'{raw}/TCATS/goncalves_{y}.txt', sep='|', header=None, usecols=[0, 2, 22],
                            dtype=str, quoting=csv.QUOTE_NONE, na_filter=False, encoding='latin-1',
                            on_bad_lines='skip').fillna('')
        court = pd.DataFrame({'citationnumber': _strip(court[0]).str.upper().values,
                              'countynum': _num(court[2]).values,
                              'court_viol': _num(court[22]).values})
        m = keys.merge(court, on=['citationnumber', 'countynum'], how='inner')
        diff = m['viol_code'].notna() & m['court_viol'].notna() & (m['viol_code'] != m['court_viol'])
        flagged.append(m.loc[diff, ['citationnumber', 'countynum']])
        print(f'read TCATS {y}')
    flagged = pd.concat(flagged).drop_duplicates().assign(companion3=True)
    fhp = fhp.merge(flagged, on=['citationnumber', 'countynum'], how='left')
    fhp['companion3'] = fhp['companion3'].eq(True)
    return fhp


# ----------------------------------------------------------------------------------------------
# 04-process_officer.do: match FHP citations to FDLE officer ids by name + employment spell
# ----------------------------------------------------------------------------------------------
def _lower_trim(s: pd.Series) -> pd.Series:
    return s.fillna('').astype(str).str.strip(' ').str.lower()


def match_officers(raw: str, fhp: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')     # openpyxl "unknown extension" warnings
        agencies = pd.read_excel(f'{raw}/FDLE/agencies.xlsx')
        emp = pd.read_excel(f'{raw}/FDLE/employment.xlsx')
        person = pd.read_excel(f'{raw}/FDLE/person_data.xlsx')
    fhp_nbr = agencies.loc[agencies['agcy_name'].str.contains('Highway Safety', na=False), 'agcy_nbr'].mean()

    # FHP law-enforcement employment spells
    emp = emp.loc[(emp['agcy_nbr'] == fhp_nbr) & (emp['employ_class'] == 'LE')]
    sep_year = emp['separation_date'].dt.year
    emp = emp.loc[~((sep_year < 2005) & sep_year.notna())]
    spells = pd.DataFrame({'person_nbr': emp['person_nbr'].values,
                           'start': emp['employ_start_date'].values,
                           'end': emp['separation_date'].fillna(pd.Timestamp('2019-01-01')).values})

    # officer names
    names = pd.DataFrame({'person_nbr': person['person_nbr'].values,
                          'last': _lower_trim(person['last_name']).values,
                          'first': _lower_trim(person['first_name']).values,
                          'middle': _lower_trim(person['middle_name']).values})
    names.loc[names['middle'].str.fullmatch('†+'), 'middle'] = ''
    names = names.drop_duplicates().drop_duplicates('person_nbr')
    spells = names.merge(spells, on='person_nbr', how='inner')
    spells = spells.sort_values(['person_nbr', 'start', 'end'], ascending=[True, True, False])
    spells = spells.drop_duplicates(['person_nbr', 'start']).reset_index(drop=True)

    # 2B: officer last name is unique among FHP officers -> match directly
    persons = spells.drop_duplicates('person_nbr')
    n_person = persons.groupby('last')['person_nbr'].transform('size')
    unique_last = persons.loc[n_person == 1, ['person_nbr', 'last']]
    cites = pd.DataFrame({'citationnumber': fhp['citationnumber'].values,
                          'countynum': fhp['countynum'].values,
                          'date': STATA_EPOCH + pd.to_timedelta(fhp['date'].values, unit='D'),
                          'cite_first': _lower_trim(fhp['OfficerFirst']).values,
                          'cite_middle': _lower_trim(fhp['OfficerMiddle']).values,
                          'last': _lower_trim(fhp['OfficerLast']).values})
    cites = cites.merge(unique_last, on='last', how='left')
    matched = [cites.loc[cites['person_nbr'].notna(), ['citationnumber', 'countynum', 'person_nbr']]]
    unmatched = cites.loc[cites['person_nbr'].isna()].drop(columns='person_nbr')

    # 2C: all candidate spells of officers sharing the last name
    multi_ids = persons.loc[n_person > 1, 'person_nbr']
    cand = spells.loc[spells['person_nbr'].isin(multi_ids)]
    j = unmatched.merge(cand, on='last', how='inner')
    j['stopid'] = j.groupby(['citationnumber', 'countynum', 'date'], sort=False, dropna=False).ngroup()

    def take_unique(j):
        n = j.groupby('stopid')['stopid'].transform('size')
        matched.append(j.loc[n == 1, ['citationnumber', 'countynum', 'person_nbr']])
        return j.loc[n != 1]

    def keep_best(j, match):
        anym = match.groupby(j['stopid']).transform('max')
        return j.loc[~(anym & ~match)]

    # 2D-I: citation date within the employment spell
    j = j.loc[(j['date'] >= j['start']) & (j['date'] <= j['end'])]
    j = take_unique(j)
    # 2D-II: full name
    full_cite = j['cite_first'] + ' ' + j['cite_middle'] + ' ' + j['last']
    full_person = j['first'] + ' ' + j['middle'] + ' ' + j['last']
    j = take_unique(keep_best(j, full_cite == full_person))
    # 2D-III: first name
    j = take_unique(keep_best(j, (j['cite_first'] == j['first']) & (j['cite_first'] != '')))
    # 2D-IV: first initial
    cfi = j['cite_first'].str[:1]
    j = take_unique(keep_best(j, (cfi == j['first'].str[:1]) & (cfi != '')))

    out = pd.concat(matched, ignore_index=True).rename(columns={'person_nbr': 'officerid'})
    return out


# ----------------------------------------------------------------------------------------------
# 10-build_stopsfhp.do: stop information
# ----------------------------------------------------------------------------------------------
def add_stop_info(fhp: pd.DataFrame, seed: int = 6615230) -> pd.DataFrame:
    p, s = fhp['postedspeed'], fhp['speeddiff']
    fhp['speedsample'] = ((fhp['viol_code'] == SPEEDING_CODE) & p.notna() & s.notna()
                          & (p >= 25) & (p <= 70) & (s >= 6) & (s <= 29))
    fhp['companion'] = fhp['crash'] | fhp['companion1'] | fhp['companion2'] | fhp['companion3']

    # hours / shifts (hour was already shifted +12 for PM above)
    hour = fhp['hour'].values.copy()
    hour = np.where((hour < 12) & (fhp['am'].values == 0), hour + 12, hour)
    dateadj = fhp['date'].values - ((hour <= 5) & ~np.isnan(hour))
    shift = np.full(len(fhp), np.nan)
    shift[(hour >= 6) & (hour < 14)] = 1
    shift[(hour >= 14) & (hour < 22)] = 2
    shift[((hour >= 22) | (hour < 6)) & ~np.isnan(hour)] = 3
    shift_miss = np.isnan(hour)
    cut1 = np.mean(shift[~shift_miss] == 1)
    cut2 = np.mean(shift[~shift_miss] == 2) + cut1
    u = np.random.default_rng(seed).uniform(size=len(fhp))
    shift = np.where(shift_miss, np.where(u < cut1, 1, np.where(u < cut2, 2, 3)), shift)
    dateadj = dateadj - (shift_miss & (shift == 1))

    adj = pd.DatetimeIndex(STATA_EPOCH + pd.to_timedelta(dateadj, unit='D'))
    fhp['offensedate'] = fhp['date']
    fhp['year'] = adj.year.values
    fhp['month'] = adj.month.values
    fhp['wknd'] = (adj.dayofweek.values >= 5).astype(int)           # Sat / Sun
    fhp['shift'] = shift
    fhp['highway'] = (fhp['postedspeed'].notna() & (fhp['postedspeed'] >= 55)).astype(int)

    d = fhp['dlnumber']
    fhp['dlvalid'] = ((fhp['dlstate'] == 'FL') & (d.str.len() == 13)
                      & d.str[:1].str.match('[A-Z]') & ~d.str[1:].str.match('[A-Z]'))
    return fhp


# ----------------------------------------------------------------------------------------------
# 12-build_main.do + reghdfe e(sample): main analysis sample and instrument
# ----------------------------------------------------------------------------------------------
def build_main_sample(fhp: pd.DataFrame) -> pd.DataFrame:
    df = fhp.loc[fhp['speedsample'] & fhp['dlvalid'] & fhp['officerid'].notna() & ~fhp['companion']
                 & (fhp['year'] >= FYEAR) & (fhp['year'] <= LYEAR)]
    df = df.loc[df['speeddiff'] >= 9].copy()

    # leave-out high-fine ("harsh") rate of the officer
    harsh = (df['speeddiff'] >= 10).astype(float)
    g = df.groupby('officerid')
    sumstops, sumharsh = g['speeddiff'].transform('size'), harsh.groupby(df['officerid']).transform('sum')
    df['harsh'] = harsh.astype(int)
    df['Z'] = np.where(sumstops >= MINSTOPS, (sumharsh - harsh) / (sumstops - 1), np.nan)
    df = df.loc[df['Z'].notna()]

    # location-time fixed effect (egen group: missing if any component missing)
    fe_vars = ['countynum', 'highway', 'year', 'month', 'wknd', 'shift']
    df = df.assign(totfe=df.groupby(fe_vars, sort=True, dropna=True).ngroup() + 1)
    df.loc[df[fe_vars].isna().any(axis=1), 'totfe'] = np.nan

    nstops = df.groupby('officerid')['officerid'].transform('size')
    df = df.loc[nstops >= MINSTOPS]

    # reghdfe e(sample): drop missing FE and singleton FE cells
    df = df.loc[df['totfe'].notna()]
    df = df.loc[df.groupby('totfe')['totfe'].transform('size') > 1]
    df['totfe'] = df['totfe'].astype(int)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# 09-build_offending.do + 10-build_stopsfhp.do: past / future citations
# ----------------------------------------------------------------------------------------------
def add_citation_history(allc: pd.DataFrame, df: pd.DataFrame, window: int = 365) -> pd.DataFrame:
    """Counts citations (any agency) to the same valid FL DL with 1 < |gap in days| <= window."""
    d = allc['dlnumber']
    valid = ((allc['dlstate'] == 'FL') & (d.str.len() == 13) & d.str[:1].str.match('[A-Z]')
             & ~d.str[1:].str.match('[A-Z]') & allc['date'].notna())
    hist = allc.loc[valid & d.isin(set(df['dlnumber'])), ['dlnumber', 'date']]

    codes, uniques = pd.factorize(hist['dlnumber'])
    big = 1_000_000                                        # > range of Stata day numbers
    keys = np.sort(codes.astype(np.int64) * big + hist['date'].values.astype(np.int64))

    focal_code = pd.Index(uniques).get_indexer(df['dlnumber']).astype(np.int64)
    focal = focal_code * big + df['offensedate'].values.astype(np.int64)
    count = lambda lo, hi: (np.searchsorted(keys, focal + hi, side='right')
                            - np.searchsorted(keys, focal + lo, side='left'))
    df['cite_pre'] = count(-window, -2)
    df['cite_post'] = count(2, window)
    return df


if __name__ == '__main__':
    main()
