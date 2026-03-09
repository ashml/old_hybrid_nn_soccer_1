"""
Hybrid Neural Network Model (LVQ + BP)

Implements the full architecture from the paper:
  1. LVQ classifies the match strength contrast
  2. Appropriate BP net is selected for each team
  3. Final probabilities are combined from both teams' BP outputs

Prediction formula (from paper Section 3.4):
  Op(A) = [P_awin, P_adraw, P_alose]
  Op(B) = [P_bwin, P_bdraw, P_blose]

  Final:
    win  = (P_awin  + P_blose) / 2  (normalized)
    draw = (P_adraw + P_bdraw) / 2
    lose = (P_alose + P_bwin)  / 2
"""

import os
import numpy as np
import pickle
from collections import defaultdict

from .lvq import LVQ
from .bp_net import TeamBPSet


MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


class HybridSoccerModel:
    def __init__(self, bp_epochs=500, bp_hidden=15, bp_lr=0.05, bp_momentum=0.9,
                 lvq_epochs=300, lvq_lr=0.01):
        self.bp_kwargs = dict(
            n_input=14, n_hidden=bp_hidden, n_output=3,
            learning_rate=bp_lr, momentum=bp_momentum, epochs=bp_epochs
        )
        self.lvq_kwargs = dict(epochs=lvq_epochs, learning_rate=lvq_lr)

        self.lvq = LVQ(**self.lvq_kwargs)
        self.team_bp_sets = {}   # team_name -> TeamBPSet
        self._trained = False

    def _get_or_create_team(self, team):
        if team not in self.team_bp_sets:
            self.team_bp_sets[team] = TeamBPSet(**self.bp_kwargs)
        return self.team_bp_sets[team]

    def train(self, samples, verbose=False):
        """
        Train the hybrid model on processed samples.

        Args:
            samples: output of data_processor.load_and_process()
            verbose: print training progress
        """
        if not samples:
            raise ValueError("No training samples provided.")

        # ── 1. Train LVQ ──────────────────────────────────────────────────
        print("Training LVQ (coarse stage)...")
        lvq_X = np.array([s['lvq_input'] for s in samples])
        lvq_y = np.array([s['lvq_class'] for s in samples])
        self.lvq.fit(lvq_X, lvq_y)

        # LVQ accuracy
        preds = self.lvq.predict(lvq_X)
        acc = (preds == lvq_y).mean()
        print(f"  LVQ classification accuracy: {acc*100:.1f}%")

        # ── 2. Assign LVQ classes to each sample ──────────────────────────
        # Use predicted LVQ class (as in real inference)
        for s in samples:
            s['predicted_lvq_class'] = self.lvq.predict_one(s['lvq_input'])

        # ── 3. Build per-team training sets ───────────────────────────────
        # home_team perspective: input_vec as-is, class = predicted_lvq_class
        # away_team perspective: input_vec flipped, class = inverted
        team_data = defaultdict(lambda: {1: ([], []), 2: ([], []), 3: ([], [])})

        for s in samples:
            cls_a = s['predicted_lvq_class']
            # Invert class for away team (from their perspective)
            cls_b = {1: 3, 2: 2, 3: 1}[cls_a]

            ht, at = s['home_team'], s['away_team']
            vec = s['input_vec']
            target = s['target']  # [P_win, P_draw, P_lose] from home perspective

            # Home team A: input = full vec, target = original
            team_data[ht][cls_a][0].append(vec)
            team_data[ht][cls_a][1].append(target)

            # Away team B: swap teams in input vector; invert target
            vec_b = np.concatenate([vec[7:], vec[:7]])
            target_b = np.array([target[2], target[1], target[0]])  # flip win/lose
            team_data[at][cls_b][0].append(vec_b)
            team_data[at][cls_b][1].append(target_b)

        # ── 4. Train BP nets per team per class ───────────────────────────
        all_teams = list(team_data.keys())
        print(f"Training BP nets for {len(all_teams)} teams...")
        for team in all_teams:
            bp_set = self._get_or_create_team(team)
            for cls in [1, 2, 3]:
                X_cls, y_cls = team_data[team][cls]
                if X_cls:
                    if verbose:
                        print(f"  Team '{team}' class {cls}: {len(X_cls)} samples")
                    bp_set.fit_net(cls, X_cls, y_cls, verbose=verbose)

        self._trained = True
        print("Training complete!")
        return self

    def predict(self, home_team, away_team, input_vec, lvq_input):
        """
        Predict match outcome probabilities.

        Returns dict with:
          win_prob, draw_prob, lose_prob (from home team perspective)
          lvq_class: 1/2/3
          prediction: 'win'/'draw'/'lose'
        """
        if not self._trained:
            raise RuntimeError("Model not trained yet. Call train() first.")

        input_vec = np.array(input_vec, dtype=float)
        lvq_input = np.array(lvq_input, dtype=float)

        # Step 1: LVQ classification
        lvq_class = self.lvq.predict_one(lvq_input)
        cls_b = {1: 3, 2: 2, 3: 1}[lvq_class]

        # Step 2: Select and run BP nets
        # Team A (home)
        bp_a = self._get_team_bp(home_team)
        net_a = bp_a.get_net(lvq_class)
        op_a = net_a.predict_proba(input_vec)  # [P_awin, P_adraw, P_alose]

        # Team B (away) — flipped input vector
        vec_b = np.concatenate([input_vec[7:], input_vec[:7]])
        bp_b = self._get_team_bp(away_team)
        net_b = bp_b.get_net(cls_b)
        op_b = net_b.predict_proba(vec_b)  # [P_bwin, P_bdraw, P_blose]

        # Step 3: Combine outputs (formula from paper Section 3.4)
        win  = (op_a[0] + op_b[2]) / 2
        draw = (op_a[1] + op_b[1]) / 2
        lose = (op_a[2] + op_b[0]) / 2

        total = win + draw + lose
        win  /= total
        draw /= total
        lose /= total

        pred = ['win', 'draw', 'lose'][np.argmax([win, draw, lose])]

        return {
            'home_team':  home_team,
            'away_team':  away_team,
            'win_prob':   round(float(win),  4),
            'draw_prob':  round(float(draw), 4),
            'lose_prob':  round(float(lose), 4),
            'prediction': pred,
            'lvq_class':  int(lvq_class),
            'lvq_label':  {1: 'home_stronger', 2: 'matched', 3: 'home_weaker'}[lvq_class],
        }

    def _get_team_bp(self, team):
        """Return team's BP set; create a default one if unknown team."""
        if team in self.team_bp_sets:
            return self.team_bp_sets[team]
        # Unknown team — return a generic untrained net
        return TeamBPSet(**self.bp_kwargs)

    def evaluate(self, samples):
        """Evaluate model accuracy on test samples."""
        correct = 0
        total   = len(samples)
        results = []

        for s in samples:
            pred = self.predict(
                s['home_team'], s['away_team'],
                s['input_vec'], s['lvq_input']
            )
            actual = s['result']
            is_correct = pred['prediction'] == actual
            if is_correct:
                correct += 1
            results.append({
                'home_team': s['home_team'],
                'away_team': s['away_team'],
                'actual':    actual,
                'predicted': pred['prediction'],
                'correct':   is_correct,
                'win_prob':  pred['win_prob'],
                'draw_prob': pred['draw_prob'],
                'lose_prob': pred['lose_prob'],
            })

        accuracy = correct / total if total > 0 else 0
        return {
            'accuracy':    round(accuracy, 4),
            'correct':     correct,
            'total':       total,
            'details':     results
        }

    def save(self, model_dir=None):
        """Save all model components."""
        save_dir = model_dir or MODEL_DIR
        os.makedirs(save_dir, exist_ok=True)

        self.lvq.save(os.path.join(save_dir, 'lvq.pkl'))

        for team, bp_set in self.team_bp_sets.items():
            safe_name = team.replace(' ', '_').replace('/', '_')
            bp_set.save(os.path.join(save_dir, f'bp_{safe_name}.pkl'))

        meta = {
            'teams': list(self.team_bp_sets.keys()),
            'bp_kwargs': self.bp_kwargs,
            'lvq_kwargs': self.lvq_kwargs,
            '_trained': self._trained,
        }
        with open(os.path.join(save_dir, 'meta.pkl'), 'wb') as f:
            pickle.dump(meta, f)

        print(f"Model saved to '{save_dir}'")

    @staticmethod
    def load(model_dir=None):
        """Load all model components."""
        load_dir = model_dir or MODEL_DIR

        with open(os.path.join(load_dir, 'meta.pkl'), 'rb') as f:
            meta = pickle.load(f)

        model = HybridSoccerModel()
        model.bp_kwargs = meta['bp_kwargs']
        model.lvq_kwargs = meta['lvq_kwargs']
        model._trained = meta['_trained']

        model.lvq = LVQ.load(os.path.join(load_dir, 'lvq.pkl'))

        for team in meta['teams']:
            safe_name = team.replace(' ', '_').replace('/', '_')
            path = os.path.join(load_dir, f'bp_{safe_name}.pkl')
            if os.path.exists(path):
                model.team_bp_sets[team] = TeamBPSet.load(path)

        return model
