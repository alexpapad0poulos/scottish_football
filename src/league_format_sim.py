import numpy as np
from src.table import initialise_table, update_table
from tqdm import tqdm as _tqdm
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
# -------------------------
# MATCH SIMULATION
# -------------------------
def simulate_match(params, home_idx, away_idx):
    mu = params['mu']
    home_adv = params['home_adv']
    attack = params['attack']
    defence = params['defence']
    r = params['r']

    lam_home = np.exp(mu + home_adv + attack[home_idx] - defence[away_idx])
    lam_away = np.exp(mu + attack[away_idx] - defence[home_idx])

    p_home = r / (r + lam_home)
    p_away = r / (r + lam_away)

    hg = np.random.negative_binomial(r, p_home)
    ag = np.random.negative_binomial(r, p_away)

    return hg, ag

# -------------------------
# PARAMETER UNPACKING
# -------------------------
def unpack_params(row, n_teams):
    attack = np.array([row[f'attack_raw_{i}'] for i in range(n_teams)]) #* row['sigma_attack']
    defence = np.array([row[f'defence_raw_{i}'] for i in range(n_teams)]) #* row['sigma_defence']
    #attack -= attack.mean()
    #defence -= defence.mean()
    return dict(
        mu=row['mu'],
        home_adv=row['home_adv'],
        r=row['r'],
        attack=attack,
        defence=defence,
    )

# -------------------------
# SEASON SIMULATION
# -------------------------
def simulate_season(fixtures, params, teams):
    table = initialise_table(teams)
    for home, away in fixtures:
        hg, ag = simulate_match(params, home, away)
        update_table(table, home, away, hg, ag)
    return table

def fixtures_no_split(team_indices, rounds=2):
    """Double round-robin by default, adjustable rounds"""
    fixtures = []
    for _ in range(rounds):
        for i in range(team_indices):
            for j in range(team_indices):
                if i != j:
                    fixtures.append((i, j))
    return fixtures

# -------------------------
# SPLIT FIXTURES
# -------------------------
def get_split_fixtures_single_round(table):
    """Scottish-style: 5 games per team in split (single round-robin)"""
    ranked = sorted(
        table.items(),
        key=lambda x: (x[1]['Pts'], x[1]['GF'] - x[1]['GA']),
        reverse=True
    )
    top6 = [t[0] for t in ranked[:6]]
    bot6 = [t[0] for t in ranked[6:]]
    split_fixtures = []
    for group in [top6, bot6]:
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                split_fixtures.append((group[i], group[j]))
    return split_fixtures

def get_split_fixtures_double_round(table):
    """32-game split: 10 games per team in split (double round-robin)"""
    ranked = sorted(
        table.items(),
        key=lambda x: (x[1]['Pts'], x[1]['GF'] - x[1]['GA']),
        reverse=True
    )
    top6 = [t[0] for t in ranked[:6]]
    bot6 = [t[0] for t in ranked[6:]]
    split_fixtures = []
    for group in [top6, bot6]:
        for i in range(len(group)):
            for j in range(len(group)):
                if i != j:
                    split_fixtures.append((group[i], group[j]))
    return split_fixtures

# -------------------------
# SPLIT SEASON SIMULATION
# -------------------------
def simulate_split_season_32(params, all_team_indices):
    """32-game season: 22 Phase 1 + 10 Phase 2"""
    # Phase 1: double round-robin
    p1_fixtures = fixtures_no_split(len(all_team_indices), rounds=2)
    table = initialise_table(all_team_indices)
    for home, away in p1_fixtures:
        hg, ag = simulate_match(params, home, away)
        update_table(table, home, away, hg, ag)
    # Phase 2: double round-robin split
    p2_fixtures = get_split_fixtures_double_round(table)
    for home, away in p2_fixtures:
        hg, ag = simulate_match(params, home, away)
        update_table(table, home, away, hg, ag)
    return table

def simulate_split_season_38(params, all_team_indices):
    """38-game season: 33 Phase 1 + 5 Phase 2 (Scottish style)"""
    # Phase 1: triple round-robin (22 + 11)
    p1_fixtures = []
    n = len(all_team_indices)
    # 22 games: double round-robin
    for i in range(n):
        for j in range(n):
            if i != j:
                p1_fixtures.append((i, j))
    # 11 games: single round-robin
    for i in range(n):
        for j in range(i + 1, n):
            p1_fixtures.append((i, j))
    table = initialise_table(all_team_indices)
    for home, away in p1_fixtures:
        hg, ag = simulate_match(params, home, away)
        update_table(table, home, away, hg, ag)
    # Phase 2: single round-robin split
    p2_fixtures = get_split_fixtures_single_round(table)
    for home, away in p2_fixtures:
        hg, ag = simulate_match(params, home, away)
        update_table(table, home, away, hg, ag)
    return table

# -------------------------
# GAP METRICS
# -------------------------
def gap_metrics(table, old_firm_idxs, season_type):
    if season_type == "nosplit":
        num_games_per_team = 44
    elif season_type == "split32":
        num_games_per_team = 32
    elif season_type == "split38":
        num_games_per_team = 38
    pts = np.array([table[i]['Pts'] for i in table])
    ppg = pts / num_games_per_team

    of_ppg = ppg[old_firm_idxs]
    non_of_ppg = np.array([ppg[i] for i in table if i not in old_firm_idxs])

    ranking = np.argsort(ppg)[::-1]
    top2 = set(ranking[:2])
    p_top2 = int(top2.issubset(set(old_firm_idxs)))
    gap_of3 = np.min(of_ppg) - np.max(non_of_ppg)

    return {
        'gap_mean': of_ppg.mean() - non_of_ppg.mean(),
        'gap_median': np.median(of_ppg) - np.median(non_of_ppg),
        'gap_of3': gap_of3,
        'p_top2': p_top2,
    }

# -------------------------
# RUN COMPARISON
# -------------------------
def run_comparison(result, n_teams, old_firm_idxs, n_sims=1000):
    gaps_ns = []
    gaps_sp32 = []
    gaps_sp38 = []

    posterior = result.posterior.sample(n_sims)
    all_team_indices = list(range(n_teams))

    for _, row in _tqdm(posterior.iterrows()):
        params = unpack_params(row, n_teams)

        # 44-game no split
        f_ns = fixtures_no_split(n_teams)
        table_ns = simulate_season(f_ns, params, all_team_indices)
        gaps_ns.append(gap_metrics(table_ns, old_firm_idxs, "nosplit"))

        # 32-game split
        table_sp32 = simulate_split_season_32(params, all_team_indices)
        gaps_sp32.append(gap_metrics(table_sp32, old_firm_idxs, "split32"))

        # 38-game split
        table_sp38 = simulate_split_season_38(params, all_team_indices)
        gaps_sp38.append(gap_metrics(table_sp38, old_firm_idxs, "split38"))

    return np.array(gaps_ns), np.array(gaps_sp32), np.array(gaps_sp38)

# -------------------------
# DICT LIST TO METRIC ARRAYS
# -------------------------
def dictlist_to_metric_dict(dict_list):
    metrics = dict_list[0].keys()
    return {m: np.array([d[m] for d in dict_list]) for m in metrics}

# -------------------------
# VISUALISATION
# -------------------------
def visualise_metrics(gaps_ns_dict, gaps_sp32_dict, gaps_sp38_dict, metrics=None):
    if metrics is None:
        metrics = list(gaps_ns_dict.keys())

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5*n_metrics, 4))
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        ns = gaps_ns_dict[metric]
        sp32 = gaps_sp32_dict[metric]
        sp38 = gaps_sp38_dict[metric]

        if metric == 'p_top2':
            ax.bar(
                ['No split', 'Split 32', 'Split 38'],
                [ns.mean(), sp32.mean(), sp38.mean()],
                yerr=[ns.std()/np.sqrt(len(ns)), sp32.std()/np.sqrt(len(sp32)), sp38.std()/np.sqrt(len(sp38))],
                alpha=0.7
            )
            ax.set_ylim(0,1)
            ax.set_ylabel("Probability")
            ax.set_title("P(Old Firm finish top 2)")
            print([ns.mean(), sp32.mean(), sp38.mean()])
            continue

        sns.kdeplot(ns, fill=True, ax=ax, label="No split")
        sns.kdeplot(sp32, fill=True, ax=ax, label="Split 32")
        sns.kdeplot(sp38, fill=True, ax=ax, label="Split 38")

        def median_ci(arr):
            med = np.median(arr)
            ci68 = np.percentile(arr, [16,84])
            return med, ci68

        med_ns, ci_ns = median_ci(ns)
        med_sp32, ci_sp32 = median_ci(sp32)
        med_sp38, ci_sp38 = median_ci(sp38)

        # medians and 68% CI lines
        for med, ci, color in zip([med_ns, med_sp32, med_sp38], [ci_ns, ci_sp32, ci_sp38], ['blue','orange','green']):
            ax.axvline(med, color=color, linestyle='--')
            ax.fill_betweenx([0,ax.get_ylim()[1]], ci[0], ci[1], color=color, alpha=0.2)

        ax.set_title(metric)
        ax.set_xlabel("PPG gap")
        ax.set_ylabel("Density")
        ax.legend()

    plt.tight_layout()
    plt.savefig("gap_metrics_comparison_3way.png")
    plt.show()

    
def run_presplit_validation(result, fixtures, team_names, actual_pts_dict, n_sims=1000):
    n_teams = len(team_names)
    posterior = result.posterior.sample(n_sims)
    all_sim_points = []

    print(f"Simulating {n_sims} seasons (33 games each)...")
    for _, row in _tqdm(posterior.iterrows(), total=n_sims):
        params = unpack_params(row, n_teams)
        table = initialise_table(list(range(n_teams)))
        for home, away in fixtures:
            hg, ag = simulate_match(params, home, away)
            update_table(table, home, away, hg, ag)
            
        points = np.array([table[i]['Pts'] for i in range(n_teams)])
        all_sim_points.append(points)

    # Prepare Data
    df_sim = pd.DataFrame(np.array(all_sim_points), columns=team_names)
    sorted_teams = sorted(actual_pts_dict, key=actual_pts_dict.get, reverse=True)

    # VISUALISATION
    plt.figure(figsize=(12, 9))
    
    for i, team in enumerate(sorted_teams):
        team_data = df_sim[team]
        
        # Calculate Percentiles
        # 90% interval: 5th to 95th
        # 68% interval: 16th to 84th
        p05, p16, p50, p84, p95 = np.percentile(team_data, [5, 16, 50, 84, 95])
        
        # Draw the 90% Interval (Thin line)
        plt.hlines(i, p05, p95, color='skyblue', lw=2, alpha=0.5, label='90% CI' if i == 0 else "")
        
        # Draw the 68% Interval (Thicker line)
        plt.hlines(i, p16, p84, color='steelblue', lw=6, alpha=0.8, label='68% CI' if i == 0 else "")
        
        # Draw the Median (White dot or line)
        plt.plot(p50, i, 'wo', markersize=4, zorder=4)

    # Plot the ACTUAL points
    actual_values = [actual_pts_dict[t] for t in sorted_teams]
    plt.scatter(actual_values, range(len(sorted_teams)), 
                color='red', marker='D', s=70, label='Actual Standings (Match 33)', zorder=5)

    # Formatting
    plt.yticks(range(len(sorted_teams)), sorted_teams)
    plt.title('2003/04 Pre-Split Validation: Predicted vs Actual Points (33 Games)', fontsize=14)
    plt.xlabel('Total Points')
    plt.gca().invert_yaxis()  # Put highest point team at the top
    plt.grid(axis='x', linestyle='--', alpha=0.3)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig("pre_split_validation_multi_ci.png")
    plt.show()
