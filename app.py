#!/usr/bin/env python3
"""
app.py — REST API for Hybrid Soccer Prediction Service

Endpoints:
  GET  /                        Health check
  GET  /teams                   List all known teams
  POST /predict                 Predict single match
  POST /predict/batch           Predict multiple matches from CSV
  POST /train                   Retrain model from uploaded CSV
  GET  /model/info              Model metadata
"""

import os
import sys
import json
import tempfile
import traceback

from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(__file__))

from src.data_processor import load_and_process, build_prediction_input, get_all_teams
from src.hybrid_model import HybridSoccerModel

app = Flask(__name__)

MODEL_DIR     = os.environ.get('MODEL_DIR', 'models')
DATA_STORE    = {}   # holds team_history, team_game_count after last train/load


def load_model_and_data():
    """Try to load pre-trained model."""
    global DATA_STORE
    model = None
    if os.path.exists(os.path.join(MODEL_DIR, 'meta.pkl')):
        try:
            model = HybridSoccerModel.load(MODEL_DIR)
            print(f"Model loaded from '{MODEL_DIR}'")
        except Exception as e:
            print(f"Could not load model: {e}")
    return model


# Load model at startup
_model = load_model_and_data()


def get_model():
    global _model
    return _model


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
def health():
    m = get_model()
    return jsonify({
        'status': 'ok',
        'service': 'Hybrid Soccer Predictor (LVQ + BP)',
        'model_loaded': m is not None and m._trained,
        'teams_known': len(m.team_bp_sets) if m else 0,
    })


@app.route('/teams', methods=['GET'])
def list_teams():
    m = get_model()
    if not m:
        return jsonify({'error': 'Model not loaded'}), 503
    teams = sorted(m.team_bp_sets.keys())
    return jsonify({'teams': teams, 'count': len(teams)})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict a single match.

    JSON body:
    {
      "home_team": "Juventus",
      "away_team": "AC Milan",
      "home_stats": {          // optional: override computed stats
        "wins": 10, "draws": 3, "losses": 2,
        "goals_scored": 28, "goals_conceded": 12,
        "recent_results": ["win","win","draw"]  // last 3 games
      },
      "away_stats": { ... }    // same structure
    }

    If home_stats / away_stats are omitted, uses learned team history.
    """
    m = get_model()
    if not m or not m._trained:
        return jsonify({'error': 'Model not trained. POST /train first.'}), 503

    data = request.get_json(force=True)
    if not data:
        return jsonify({'error': 'JSON body required'}), 400

    home_team = data.get('home_team', '').strip()
    away_team = data.get('away_team', '').strip()

    if not home_team or not away_team:
        return jsonify({'error': "'home_team' and 'away_team' are required"}), 400

    # Build features
    if DATA_STORE.get('team_history'):
        th  = DATA_STORE['team_history']
        tgc = DATA_STORE['team_game_count']

        # Override with manual stats if provided
        if 'home_stats' in data:
            th, tgc = _inject_manual_stats(home_team, data['home_stats'], th, tgc)
        if 'away_stats' in data:
            th, tgc = _inject_manual_stats(away_team, data['away_stats'], th, tgc)

        input_vec, lvq_input = build_prediction_input(home_team, away_team, th, tgc)
    else:
        # Fallback: use zero vectors (model uses learned BP weights)
        import numpy as np
        input_vec = _stats_to_features(data.get('home_stats'), 1.0,
                                        data.get('away_stats'), 0.5)
        lvq_input = _build_lvq_input(input_vec)

    try:
        result = m.predict(home_team, away_team, input_vec, lvq_input)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Predict multiple matches from a CSV file.

    Upload a CSV with columns:
      home_team, away_team
    (optionally: home_wins, home_draws, home_losses, home_goals, home_conceded,
                 away_wins, away_draws, away_losses, away_goals, away_conceded)

    Returns JSON array of predictions.
    """
    m = get_model()
    if not m or not m._trained:
        return jsonify({'error': 'Model not trained. POST /train first.'}), 503

    if 'file' not in request.files:
        return jsonify({'error': 'CSV file required (field name: file)'}), 400

    file = request.files['file']
    try:
        import pandas as pd
        import numpy as np
        import io

        content = file.read().decode('utf-8')
        df = pd.read_csv(io.StringIO(content))
        df.columns = [c.strip().lower() for c in df.columns]

        results = []
        th  = DATA_STORE.get('team_history', {})
        tgc = DATA_STORE.get('team_game_count', {})

        for _, row in df.iterrows():
            ht = str(row.get('home_team', '')).strip()
            at = str(row.get('away_team', '')).strip()
            if not ht or not at:
                continue

            # Build input from stored history or manual cols
            if has_manual_stats(row):
                hs = extract_team_stats(row, 'home')
                as_ = extract_team_stats(row, 'away')
                input_vec = _stats_to_features(hs, 1.0, as_, 0.5)
            else:
                input_vec, _ = build_prediction_input(ht, at, th, tgc)

            lvq_input = _build_lvq_input(input_vec)
            pred = m.predict(ht, at, input_vec, lvq_input)
            results.append(pred)

        return jsonify({'predictions': results, 'count': len(results)})

    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/train', methods=['POST'])
def train():
    """
    Retrain the model from a CSV file.

    Upload CSV with columns:
      date (optional), home_team, away_team, home_score, away_score

    Query params:
      epochs=500, hidden=15, min_games=6, test_split=0.2
    """
    global _model, DATA_STORE

    if 'file' not in request.files:
        return jsonify({'error': 'CSV file required (field name: file)'}), 400

    epochs      = int(request.args.get('epochs', 500))
    hidden      = int(request.args.get('hidden', 15))
    min_games   = int(request.args.get('min_games', 6))
    test_split  = float(request.args.get('test_split', 0.2))

    file = request.files['file']

    try:
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False, mode='wb') as f:
            f.write(file.read())
            tmp_path = f.name

        samples, team_history, team_game_count = load_and_process(
            tmp_path, min_games=min_games
        )
        os.unlink(tmp_path)

        if len(samples) < 10:
            return jsonify({'error': f'Too few samples ({len(samples)}). Need ≥10.'}), 400

        split = int(len(samples) * (1 - test_split))
        train_s = samples[:split]
        test_s  = samples[split:]

        model = HybridSoccerModel(bp_epochs=epochs, bp_hidden=hidden)
        model.train(train_s)

        eval_result = model.evaluate(test_s) if test_s else None
        model.save(MODEL_DIR)

        # Store for prediction use
        _model = model
        DATA_STORE = {'team_history': team_history, 'team_game_count': team_game_count}

        return jsonify({
            'status': 'trained',
            'train_samples': len(train_s),
            'test_samples': len(test_s),
            'teams': len(model.team_bp_sets),
            'accuracy': eval_result['accuracy'] if eval_result else None,
        })

    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/model/info', methods=['GET'])
def model_info():
    m = get_model()
    if not m:
        return jsonify({'trained': False})
    return jsonify({
        'trained': m._trained,
        'teams': len(m.team_bp_sets),
        'team_list': sorted(m.team_bp_sets.keys()),
        'bp_hidden': m.bp_kwargs.get('n_hidden'),
        'bp_epochs': m.bp_kwargs.get('epochs'),
    })


# ── Helper functions ────────────────────────────────────────────────────────

def _stats_to_features(home_stats, home_val, away_stats, away_val):
    """Build 14-dim feature vector from manual stats dicts."""
    import numpy as np

    def stats_to_7(s, ha_val):
        if not s:
            return np.zeros(7)
        w = float(s.get('wins', 0))
        d = float(s.get('draws', 0))
        l = float(s.get('losses', 0))
        n = max(w + d + l, 1)
        gs = float(s.get('goals_scored', s.get('goals', 0)))
        gc = float(s.get('goals_conceded', s.get('conceded', 0)))
        recent = s.get('recent_results', [])
        scores = {'win': 3, 'draw': 1, 'lose': 0}
        morale = sum(w_ * scores.get(r, 0) for w_, r in
                     zip([3, 2, 1], recent[:3]))
        return np.array([w/n, d/n, l/n, gs/n, gc/n, morale, ha_val])

    h = stats_to_7(home_stats, home_val)
    a = stats_to_7(away_stats, away_val)
    return np.concatenate([h, a])


def _build_lvq_input(input_vec):
    import numpy as np
    h_avg_goals = input_vec[3]
    a_avg_goals = input_vec[10]
    h_avg_net   = input_vec[3] - input_vec[4]
    a_avg_net   = input_vec[10] - input_vec[11]
    return np.array([h_avg_goals - a_avg_goals, h_avg_net - a_avg_net])


def _inject_manual_stats(team, stats, th, tgc):
    import copy
    th = dict(th)
    tgc = dict(tgc)
    w = int(stats.get('wins', 0))
    d = int(stats.get('draws', 0))
    l = int(stats.get('losses', 0))
    gs = int(stats.get('goals_scored', stats.get('goals', 0)))
    gc = int(stats.get('goals_conceded', stats.get('conceded', 0)))
    recent = stats.get('recent_results', [])
    history = []
    for r in recent:
        history.append({'goals_scored': 1, 'goals_conceded': 1, 'result': r})
    th[team] = history
    tgc[team] = len(history)
    return th, tgc


def has_manual_stats(row):
    cols = set(row.index)
    return 'home_wins' in cols or 'home_goals' in cols


def extract_team_stats(row, prefix):
    return {
        'wins':          row.get(f'{prefix}_wins', 0),
        'draws':         row.get(f'{prefix}_draws', 0),
        'losses':        row.get(f'{prefix}_losses', 0),
        'goals_scored':  row.get(f'{prefix}_goals', row.get(f'{prefix}_goals_scored', 0)),
        'goals_conceded': row.get(f'{prefix}_conceded', row.get(f'{prefix}_goals_conceded', 0)),
    }


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"\nStarting Hybrid Soccer Predictor API on port {port}")
    print("Endpoints:")
    print("  GET  /             — health check")
    print("  GET  /teams        — list known teams")
    print("  POST /predict      — predict single match (JSON)")
    print("  POST /predict/batch — predict from CSV file")
    print("  POST /train        — train from CSV file")
    print("  GET  /model/info   — model metadata\n")
    app.run(host='0.0.0.0', port=port, debug=False)
