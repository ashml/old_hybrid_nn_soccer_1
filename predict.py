#!/usr/bin/env python3
"""
predict.py — Command-line prediction tool

Usage:
  # Predict from a CSV of matches
  python predict.py --data data/serie_a.csv --match "Juventus vs Inter"
  python predict.py --data data/serie_a.csv --batch data/predict_batch.csv
  python predict.py --data data/serie_a.csv --interactive
"""

import os
import sys
import argparse
import json

sys.path.insert(0, os.path.dirname(__file__))

from src.data_processor import load_and_process, build_prediction_input
from src.hybrid_model import HybridSoccerModel


def print_prediction(pred):
    print(f"\n{'='*50}")
    print(f"  {pred['home_team']}  vs  {pred['away_team']}")
    print(f"{'='*50}")
    print(f"  Strength:   {pred['lvq_label']}")
    print(f"  Win:        {pred['win_prob']*100:5.1f}%")
    print(f"  Draw:       {pred['draw_prob']*100:5.1f}%")
    print(f"  Lose:       {pred['lose_prob']*100:5.1f}%")
    print(f"  Prediction: *** {pred['prediction'].upper()} ***")
    print(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(description='Soccer Match Predictor')
    parser.add_argument('--data',        required=True, help='Match history CSV for building team stats')
    parser.add_argument('--model-dir',   default='models', help='Model directory')
    parser.add_argument('--match',       help='Single match e.g. "Juventus vs Inter"')
    parser.add_argument('--batch',       help='CSV file with home_team, away_team columns')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    parser.add_argument('--retrain',     action='store_true', help='Force retrain before predicting')
    parser.add_argument('--epochs',      type=int, default=500)
    parser.add_argument('--min-games',   type=int, default=6)
    args = parser.parse_args()

    # Load data
    print(f"Loading match history from '{args.data}'...")
    samples, team_history, team_game_count = load_and_process(
        args.data, min_games=args.min_games
    )
    print(f"Loaded {len(samples)} samples, {len(team_history)} teams.")

    # Load or train model
    model_meta = os.path.join(args.model_dir, 'meta.pkl')
    if not args.retrain and os.path.exists(model_meta):
        print(f"Loading model from '{args.model_dir}'...")
        model = HybridSoccerModel.load(args.model_dir)
    else:
        print("Training model...")
        model = HybridSoccerModel(bp_epochs=args.epochs)
        model.train(samples)
        model.save(args.model_dir)

    def do_predict(home, away):
        input_vec, lvq_input = build_prediction_input(home, away, team_history, team_game_count)
        return model.predict(home, away, input_vec, lvq_input)

    # Single match
    if args.match:
        parts = [p.strip() for p in args.match.split('vs')]
        if len(parts) != 2:
            print("Format: 'Team A vs Team B'")
            sys.exit(1)
        pred = do_predict(parts[0], parts[1])
        print_prediction(pred)

    # Batch prediction
    elif args.batch:
        import pandas as pd
        df = pd.read_csv(args.batch)
        df.columns = [c.strip().lower() for c in df.columns]
        print(f"\nBatch predictions ({len(df)} matches):")
        for _, row in df.iterrows():
            ht = str(row['home_team']).strip()
            at = str(row['away_team']).strip()
            pred = do_predict(ht, at)
            print_prediction(pred)

    # Interactive mode
    elif args.interactive:
        teams = sorted(team_history.keys())
        print(f"\nKnown teams: {', '.join(teams)}")
        print("Type 'quit' to exit.\n")
        while True:
            try:
                home = input("Home team: ").strip()
                if home.lower() == 'quit':
                    break
                away = input("Away team: ").strip()
                if away.lower() == 'quit':
                    break
                pred = do_predict(home, away)
                print_prediction(pred)
            except (KeyboardInterrupt, EOFError):
                break

    else:
        # Default: show evaluation stats
        print("\nNo prediction mode specified. Evaluating model on last 20% of data...")
        split = int(len(samples) * 0.8)
        test_s = samples[split:]
        if test_s:
            result = model.evaluate(test_s)
            print(f"\nAccuracy: {result['accuracy']*100:.1f}%  "
                  f"({result['correct']}/{result['total']})")


if __name__ == '__main__':
    main()
