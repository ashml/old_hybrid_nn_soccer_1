#!/usr/bin/env python3
"""
train.py — Train the Hybrid Soccer Prediction Model

Usage:
  python train.py --data data/serie_a.csv
  python train.py --data data/serie_a.csv --epochs 800 --hidden 15 --test-split 0.2
"""

import os
import sys
import argparse
import json

sys.path.insert(0, os.path.dirname(__file__))

from src.data_processor import load_and_process
from src.hybrid_model import HybridSoccerModel


def main():
    parser = argparse.ArgumentParser(description='Train Hybrid Soccer Predictor')
    parser.add_argument('--data',        required=True,     help='Path to match history CSV')
    parser.add_argument('--epochs',      type=int, default=500, help='BP training epochs')
    parser.add_argument('--hidden',      type=int, default=15,  help='Hidden layer size')
    parser.add_argument('--lr',          type=float, default=0.05, help='Learning rate')
    parser.add_argument('--min-games',   type=int, default=6,   help='Min games before prediction')
    parser.add_argument('--test-split',  type=float, default=0.2, help='Test split fraction')
    parser.add_argument('--model-dir',   default='models',    help='Directory to save model')
    parser.add_argument('--verbose',     action='store_true', help='Verbose BP training')
    args = parser.parse_args()

    # ── Load & process data ────────────────────────────────────────────────
    print(f"\nLoading data from '{args.data}'...")
    samples, team_history, team_game_count = load_and_process(
        args.data, min_games=args.min_games
    )
    print(f"Total samples: {len(samples)}")
    print(f"Teams found:   {len(team_history)}")

    if len(samples) < 10:
        print("ERROR: Too few samples. Check your CSV format.")
        sys.exit(1)

    # ── Train / test split ─────────────────────────────────────────────────
    split = int(len(samples) * (1 - args.test_split))
    train_samples = samples[:split]
    test_samples  = samples[split:]
    print(f"Train: {len(train_samples)}  Test: {len(test_samples)}")

    # ── Build and train model ──────────────────────────────────────────────
    model = HybridSoccerModel(
        bp_epochs=args.epochs,
        bp_hidden=args.hidden,
        bp_lr=args.lr,
    )

    print("\n" + "="*50)
    model.train(train_samples, verbose=args.verbose)
    print("="*50)

    # ── Evaluate ───────────────────────────────────────────────────────────
    if test_samples:
        print("\nEvaluating on test set...")
        eval_result = model.evaluate(test_samples)
        print(f"\n{'='*50}")
        print(f"  Test Accuracy: {eval_result['accuracy']*100:.1f}%")
        print(f"  Correct:       {eval_result['correct']}/{eval_result['total']}")
        print(f"{'='*50}")

        # Save evaluation report
        os.makedirs(args.model_dir, exist_ok=True)
        report_path = os.path.join(args.model_dir, 'eval_report.json')
        with open(report_path, 'w') as f:
            # Save summary without full details for brevity
            summary = {k: v for k, v in eval_result.items() if k != 'details'}
            summary['sample_predictions'] = eval_result['details'][:20]
            json.dump(summary, f, indent=2)
        print(f"\nEvaluation report saved to '{report_path}'")

    # ── Save model ─────────────────────────────────────────────────────────
    model.save(args.model_dir)
    print(f"\nModel saved to '{args.model_dir}/'")
    print("Done! Run 'python app.py' to start the prediction API.")


if __name__ == '__main__':
    main()
