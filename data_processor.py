"""
Data Processor: computes features from raw match history.

Expected CSV format (match history):
  date, home_team, away_team, home_score, away_score

Features computed per team per match (14 total for both teams):
  win_ratio    = wins / games_played
  draw_ratio   = draws / games_played
  lose_ratio   = losses / games_played
  avg_goals    = total_goals_scored / games_played
  avg_lose     = total_goals_conceded / games_played
  morale       = 3*result(n-1) + 2*result(n-2) + 1*result(n-3)
                 result: 3=win, 1=draw, 0=loss
  home_away    = 1.0 for home, 0.5 for away
"""

import pandas as pd
import numpy as np
from collections import defaultdict


FEATURE_NAMES = [
    'win_ratio', 'draw_ratio', 'lose_ratio',
    'avg_goals', 'avg_lose', 'morale', 'home_away'
]


def _compute_morale(results_list, n):
    """
    Compute morale before game index n.
    results_list[i] = {'result': 'win'/'draw'/'lose'} for game i
    """
    scores = {'win': 3, 'draw': 1, 'lose': 0}
    morale = 0
    for lag, weight in [(1, 3), (2, 2), (3, 1)]:
        idx = n - lag
        if idx >= 0:
            r = results_list[idx].get('result', 'lose')
            morale += weight * scores.get(r, 0)
    return morale


def _team_features_before_game(team_history, game_idx, home_away_val):
    """
    Compute the 7-dim feature vector for a team before game at index game_idx.
    team_history: list of dicts with keys: goals_scored, goals_conceded, result
    """
    if game_idx == 0:
        # No history yet — return zeros
        return np.zeros(7)

    past = team_history[:game_idx]
    n = len(past)

    wins   = sum(1 for g in past if g['result'] == 'win')
    draws  = sum(1 for g in past if g['result'] == 'draw')
    losses = sum(1 for g in past if g['result'] == 'lose')

    win_ratio  = wins / n
    draw_ratio = draws / n
    lose_ratio = losses / n
    avg_goals  = sum(g['goals_scored'] for g in past) / n
    avg_lose   = sum(g['goals_conceded'] for g in past) / n
    morale     = _compute_morale(past, game_idx)

    return np.array([win_ratio, draw_ratio, lose_ratio,
                     avg_goals, avg_lose, morale, home_away_val])


def load_and_process(csv_path, min_games=6):
    """
    Load match history CSV and build training dataset.

    Returns:
      samples: list of dicts with:
        - input_vec: 14-dim numpy array
        - lvq_input: 2-dim numpy array [avg_score_diff, avg_net_goals_diff]
        - target: [P_win, P_draw, P_lose]  (one-hot)
        - result: 'win'/'draw'/'lose' (from home team perspective)
        - home_team, away_team
        - lvq_class: 1/2/3
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Normalize column names
    rename_map = {}
    for col in df.columns:
        if 'home' in col and 'team' in col:
            rename_map[col] = 'home_team'
        elif 'away' in col and 'team' in col:
            rename_map[col] = 'away_team'
        elif 'home' in col and ('score' in col or 'goal' in col):
            rename_map[col] = 'home_score'
        elif 'away' in col and ('score' in col or 'goal' in col):
            rename_map[col] = 'away_score'
        elif 'date' in col:
            rename_map[col] = 'date'
    df = df.rename(columns=rename_map)

    # Sort by date if available
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
        df = df.sort_values('date').reset_index(drop=True)

    df['home_score'] = pd.to_numeric(df['home_score'], errors='coerce').fillna(0).astype(int)
    df['away_score'] = pd.to_numeric(df['away_score'], errors='coerce').fillna(0).astype(int)

    # Build per-team match history
    team_history = defaultdict(list)  # team -> list of game dicts in order

    # First pass: record each game in team history
    for _, row in df.iterrows():
        ht = str(row['home_team']).strip()
        at = str(row['away_team']).strip()
        hs = int(row['home_score'])
        as_ = int(row['away_score'])

        if hs > as_:
            home_res, away_res = 'win', 'lose'
        elif hs < as_:
            home_res, away_res = 'lose', 'win'
        else:
            home_res, away_res = 'draw', 'draw'

        team_history[ht].append({
            'goals_scored': hs, 'goals_conceded': as_, 'result': home_res
        })
        team_history[at].append({
            'goals_scored': as_, 'goals_conceded': hs, 'result': away_res
        })

    # Second pass: build feature vectors
    # We need to track how many games each team has played *before* this match
    team_game_count = defaultdict(int)
    samples = []

    for _, row in df.iterrows():
        ht = str(row['home_team']).strip()
        at = str(row['away_team']).strip()
        hs = int(row['home_score'])
        as_ = int(row['away_score'])

        h_idx = team_game_count[ht]
        a_idx = team_game_count[at]

        # Skip early games where teams have too little history
        if h_idx < min_games or a_idx < min_games:
            team_game_count[ht] += 1
            team_game_count[at] += 1
            continue

        h_history = team_history[ht]
        a_history = team_history[at]

        h_feat = _team_features_before_game(h_history, h_idx, 1.0)  # home
        a_feat = _team_features_before_game(a_history, a_idx, 0.5)  # away

        input_vec = np.concatenate([h_feat, a_feat])

        # LVQ input: [avg_score_diff, avg_net_goals_diff]
        h_avg_score = h_feat[3]  # avg_goals
        a_avg_score = a_feat[3]
        h_avg_net   = h_feat[3] - h_feat[4]  # avg_goals - avg_lose
        a_avg_net   = a_feat[3] - a_feat[4]

        lvq_input = np.array([h_avg_score - a_avg_score,
                               h_avg_net   - a_avg_net])

        # Determine result and target
        if hs > as_:
            result = 'win'
            target = np.array([1, 0, 0], dtype=float)
            lvq_class = 1
        elif hs == as_:
            result = 'draw'
            target = np.array([0, 1, 0], dtype=float)
            lvq_class = 2
        else:
            result = 'lose'
            target = np.array([0, 0, 1], dtype=float)
            lvq_class = 3

        samples.append({
            'input_vec': input_vec,
            'lvq_input': lvq_input,
            'target': target,
            'result': result,
            'home_team': ht,
            'away_team': at,
            'lvq_class': lvq_class,
            'home_score': hs,
            'away_score': as_,
        })

        team_game_count[ht] += 1
        team_game_count[at] += 1

    return samples, team_history, dict(team_game_count)


def build_prediction_input(home_team, away_team, team_history, team_game_count):
    """
    Build the input vector for predicting a NEW match.
    """
    h_idx = team_game_count.get(home_team, 0)
    a_idx = team_game_count.get(away_team, 0)

    h_history = team_history.get(home_team, [])
    a_history = team_history.get(away_team, [])

    h_feat = _team_features_before_game(h_history, h_idx, 1.0)
    a_feat = _team_features_before_game(a_history, a_idx, 0.5)

    input_vec = np.concatenate([h_feat, a_feat])
    lvq_input = np.array([
        h_feat[3] - a_feat[3],
        (h_feat[3] - h_feat[4]) - (a_feat[3] - a_feat[4])
    ])

    return input_vec, lvq_input


def get_all_teams(team_history):
    return sorted(team_history.keys())
