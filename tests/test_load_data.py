import os
from collections import Counter

import pandas as pd
import pytest

from src.load_data import (GAMES_PER_TEAM, MATCH_COLUMNS, TEAMS_PER_SEASON, find_season_file,
                           load_all_seasons, load_season, season_label)
from tests.conftest import DATA_DIR


def test_every_season_complete(seasons):
    """Regression for the loader silently dropping 386 matches (2001-05)."""
    assert len(seasons) == 20
    assert sum(len(s) for s in seasons) == 20 * 228
    for s in seasons:
        label = s['season'].iloc[0]
        assert len(s) == 228, label
        assert len(set(s['home']) | set(s['away'])) == TEAMS_PER_SEASON, label
        games = Counter(s['home']) + Counter(s['away'])
        assert set(games.values()) == {GAMES_PER_TEAM}, label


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


def test_team_names_consistent(seasons):
    names = set().union(*(set(s['home']) | set(s['away']) for s in seasons))
    assert len(names) == 19
    assert all(n == n.strip() and '�' not in n for n in names)


def test_season_label_and_lookup():
    assert season_label('data/scotland_200304.csv') == '200304'
    assert season_label('mock_007.csv') == '007'
    assert find_season_file(DATA_DIR, '200304').endswith('scotland_200304.csv')
    with pytest.raises(FileNotFoundError):
        find_season_file(DATA_DIR, '199900')


def test_exclude(seasons):
    rest = load_all_seasons(DATA_DIR, exclude=['200304'])
    assert len(rest) == len(seasons) - 1
    assert '200304' not in {s['season'].iloc[0] for s in rest}
    with pytest.raises(ValueError, match='unknown season'):
        load_all_seasons(DATA_DIR, exclude=['199900'])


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
