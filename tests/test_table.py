import pandas as pd

from src.load_data import season_format
from src.table import compute_table, initialise_table, rank_table, update_table


def test_update_table_results():
    t = initialise_table(['A', 'B'])
    update_table(t, 'A', 'B', 3, 1)   # home win
    update_table(t, 'B', 'A', 2, 2)   # draw
    update_table(t, 'B', 'A', 1, 0)   # home win for B
    a, b = t['A'], t['B']
    assert (a['P'], a['W'], a['D'], a['L'], a['GF'], a['GA'], a['GD'], a['Pts']) == (3, 1, 1, 1, 5, 4, 1, 4)
    assert (b['P'], b['W'], b['D'], b['L'], b['GF'], b['GA'], b['GD'], b['Pts']) == (3, 1, 1, 1, 4, 5, -1, 4)


def test_rank_tiebreaks():
    t = initialise_table(['A', 'B', 'C', 'D'])
    t['A'].update(Pts=10, GD=5, GF=10)
    t['B'].update(Pts=10, GD=5, GF=12)   # beats A on goals for
    t['C'].update(Pts=10, GD=6, GF=1)    # beats both on goal difference
    t['D'].update(Pts=11, GD=-3, GF=0)   # points first
    assert rank_table(t) == ['D', 'C', 'B', 'A']


def test_rank_groups_keep_split_order():
    t = initialise_table(['top1', 'top2', 'bot1', 'bot2'])
    t['bot1']['Pts'] = 50   # more points than the top group...
    t['top1']['Pts'] = 40
    order = rank_table(t, groups=[['top1', 'top2'], ['bot1', 'bot2']])
    assert order == ['top1', 'top2', 'bot1', 'bot2']   # ...but still finishes 3rd


def test_compute_table_points_conservation(seasons):
    for s in seasons:
        fmt = season_format(s['season'].iloc[0])
        table = compute_table(s)
        draws = (s['home_goals'] == s['away_goals']).sum()
        assert table['Pts'].sum() == 3 * (len(s) - draws) + 2 * draws
        assert table['GD'].sum() == 0
        if fmt.complete:
            assert (table['P'] == fmt.games_per_team).all()
        assert list(table['Rank']) == list(range(1, fmt.n_teams + 1))


def test_compute_table_known_champions(seasons):
    """Spot-check ignoring the split rule: champions have the most points overall."""
    by_label = {s['season'].iloc[0]: s for s in seasons}
    assert compute_table(by_label['202425']).index[0] == 'Celtic'
    assert compute_table(by_label['202021']).index[0] == 'Rangers'
    assert compute_table(by_label['200506']).index[1] == 'Hearts'


def test_compute_table_small():
    df = pd.DataFrame({'home': ['A', 'B'], 'away': ['B', 'A'],
                       'home_goals': [2, 0], 'away_goals': [0, 0]})
    table = compute_table(df)
    assert table.loc['A', 'Pts'] == 4 and table.loc['B', 'Pts'] == 1
    assert table.index[0] == 'A'
