import os
from collections import Counter

import pandas as pd
import pytest

from src.load_data import (CURTAILED, MATCH_COLUMNS, OLD_FIRM, SeasonFormat, find_season_file,
                           is_core, label_of, load_all_seasons, load_season, season_format,
                           season_label, select_seasons)
from tests.conftest import DATA_DIR


def test_every_season_matches_its_format(seasons):
    """Regression for the loader silently dropping 386 matches (2001-05)."""
    assert len(seasons) == 32
    assert sum(len(s) for s in seasons) == 6959
    for s in seasons:
        label = label_of(s)
        fmt = season_format(label)
        assert len(set(s['home']) | set(s['away'])) == fmt.n_teams, label
        games = Counter(s['home']) + Counter(s['away'])
        if fmt.complete:
            assert len(s) == fmt.n_matches, label
            assert set(games.values()) == {fmt.games_per_team}, label
        else:
            assert max(games.values()) < fmt.games_per_team, label


def test_season_format_rules():
    assert season_format('199495') == SeasonFormat(10, 36, split=False)
    assert season_format('199900') == SeasonFormat(10, 36, split=False)
    assert season_format('200001') == SeasonFormat(12, 38, split=True)
    assert season_format('201920') == SeasonFormat(12, 38, split=True, complete=False)
    assert season_format('202526').complete
    assert season_format('001') == SeasonFormat(12, 38, split=True)       # synthetic seasons
    assert SeasonFormat(10, 36, split=False).n_matches == 180
    with pytest.raises(ValueError, match='No known format'):
        season_format('199394')


def test_core_selection(seasons):
    core = select_seasons(seasons, 'core')
    labels = [label_of(s) for s in core]
    assert len(core) == 21 and labels[0] == '200001' and labels[-1] == '202526'
    assert not set(labels) & {'201213', '201314', '201415', '201516', '201920'}
    assert all(set(OLD_FIRM) <= set(s['home']) for s in core)
    no_rangers = [label_of(s) for s in seasons if 'Rangers' not in set(s['home'])]
    assert no_rangers == ['201213', '201314', '201415', '201516']
    assert [is_core(s) for s in seasons].count(True) == 21
    with pytest.raises(ValueError, match='season set'):
        select_seasons(seasons, 'some')


def test_padded_1990s_files(seasons):
    """1994-95 etc. carry hundreds of blank rows that turned goals into floats."""
    by_label = {label_of(s): s for s in seasons}
    for label in ('199495', '199596', '199697', '199900'):
        s = by_label[label]
        assert len(s) == 180
        assert pd.api.types.is_integer_dtype(s['home_goals'])


def test_curtailed_season(seasons):
    s = next(x for x in seasons if label_of(x) in CURTAILED)
    games = Counter(s['home']) + Counter(s['away'])
    assert len(s) == 179 and set(games.values()) == {29, 30}


def test_columns_types_and_order(seasons):
    for s in seasons:
        assert list(s.columns) == MATCH_COLUMNS
        assert pd.api.types.is_integer_dtype(s['home_goals'])
        assert pd.api.types.is_integer_dtype(s['away_goals'])
        assert pd.api.types.is_datetime64_any_dtype(s['date'])
        assert s['date'].is_monotonic_increasing
        assert not s.isna().any().any()


def test_both_date_formats_parse(seasons):
    by_label = {s['season'].iloc[0]: s for s in seasons}
    # 2-digit-year file and 4-digit-year file both land in the right season
    assert by_label['200001']['date'].min() == pd.Timestamp('2000-07-29')
    assert by_label['202425']['date'].min() == pd.Timestamp('2024-08-03')
    for label, s in by_label.items():
        start_year = int(label[:4])
        assert s['date'].min().year == start_year, label
        assert s['date'].max().year == start_year + 1, label


def test_team_names_consistent(seasons, core_seasons):
    names = set().union(*(set(s['home']) | set(s['away']) for s in seasons))
    core_names = set().union(*(set(s['home']) | set(s['away']) for s in core_seasons))
    assert len(core_names) == 19
    assert names - core_names == {'Raith Rvs'}
    assert all(n == n.strip() and '�' not in n for n in names)


def test_season_label_and_lookup():
    assert season_label('data/scotland_200304.csv') == '200304'
    assert season_label('mock_007.csv') == '007'
    assert find_season_file(DATA_DIR, '200304').endswith('scotland_200304.csv')
    with pytest.raises(FileNotFoundError):
        find_season_file(DATA_DIR, '199394')


def test_exclude(seasons):
    rest = load_all_seasons(DATA_DIR, exclude=['200304'])
    assert len(rest) == len(seasons) - 1
    assert '200304' not in {s['season'].iloc[0] for s in rest}
    with pytest.raises(ValueError, match='unknown season'):
        load_all_seasons(DATA_DIR, exclude=['199394'])
    core = load_all_seasons(DATA_DIR, exclude=['200304'], which='core')
    assert len(core) == 20


def _write(tmp_path, df, name='scotland_999900.csv'):
    path = os.path.join(tmp_path, name)
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def raw_season():
    return pd.read_csv(find_season_file(DATA_DIR, '202425'))


def test_short_season_rejected(tmp_path, raw_season):
    path = _write(tmp_path, raw_season.iloc[:-1])
    with pytest.raises(ValueError, match='227 matches'):
        load_season(path)


def test_missing_goals_rejected(tmp_path, raw_season):
    bad = raw_season.copy()
    bad.loc[5, 'FTHG'] = None
    with pytest.raises(ValueError, match='missing values'):
        load_season(_write(tmp_path, bad))


def test_short_ten_club_season_rejected(tmp_path):
    raw = pd.read_csv(find_season_file(DATA_DIR, '199798'))
    with pytest.raises(ValueError, match='179 matches, expected 180'):
        load_season(_write(tmp_path, raw.iloc[:-1], name='scotland_199798.csv'))


def test_twelve_clubs_in_ten_club_era_rejected(tmp_path, raw_season):
    """A 2024-25 file mislabelled as 1997-98 fails the format check."""
    with pytest.raises(ValueError, match='12 teams, expected 10'):
        load_season(_write(tmp_path, raw_season, name='scotland_199798.csv'))


def test_non_integer_goals_rejected(tmp_path, raw_season):
    bad = raw_season.copy()
    bad['FTHG'] = bad['FTHG'].astype(float)
    bad.loc[3, 'FTHG'] = 1.5
    with pytest.raises(ValueError, match='not integer'):
        load_season(_write(tmp_path, bad))


def test_unknown_date_format_rejected(tmp_path, raw_season):
    bad = raw_season.copy()
    bad['Date'] = '2024-08-03'
    with pytest.raises(ValueError, match='dates match none'):
        load_season(_write(tmp_path, bad))


def test_quoted_commas_and_extra_columns_tolerated(tmp_path, raw_season):
    """The two failure modes behind the old data loss: quoted commas and ragged rows."""
    lines = raw_season[['Div', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']].to_csv(index=False).splitlines()
    header, rows = lines[0] + ',Referee', lines[1:]
    rows = [r + ',"Walsh, N."' for r in rows]
    rows[10] += ',1.5,2.5,3.5'  # ragged row with extra trailing fields
    path = os.path.join(tmp_path, 'scotland_999900.csv')
    with open(path, 'w') as f:
        f.write('\n'.join([header] + rows) + '\n')
    assert len(load_season(path)) == 228
