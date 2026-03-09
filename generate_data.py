#!/usr/bin/env python3
"""
Generate synthetic Serie A 2001-2002 season data for testing.
Approximates the dataset used in the paper.
"""
import csv
import random
import os
from datetime import date, timedelta

random.seed(42)

TEAMS = [
    'Juventus', 'Inter', 'AC Milan', 'Lazio', 'Roma',
    'Fiorentina', 'Parma', 'Udinese', 'Atalanta', 'Bologna',
    'Verona', 'Lecce', 'Chievo', 'Torino', 'Brescia',
    'Napoli', 'Venezia', 'Reggina'
]

# Relative strength ratings (higher = stronger)
STRENGTH = {
    'Juventus': 0.90, 'Inter': 0.85, 'AC Milan': 0.88, 'Lazio': 0.80,
    'Roma': 0.82, 'Fiorentina': 0.72, 'Parma': 0.70, 'Udinese': 0.62,
    'Atalanta': 0.60, 'Bologna': 0.58, 'Verona': 0.55, 'Lecce': 0.52,
    'Chievo': 0.60, 'Torino': 0.56, 'Brescia': 0.54,
    'Napoli': 0.65, 'Venezia': 0.50, 'Reggina': 0.48
}

HOME_ADVANTAGE = 0.08


def simulate_goals(strength_diff):
    """Simulate goals for home and away team."""
    base_goals = random.gauss(1.4, 0.7)
    home_goals = max(0, int(base_goals + strength_diff * 2 + HOME_ADVANTAGE * 2 + random.gauss(0, 0.5)))
    away_goals = max(0, int(base_goals - strength_diff * 1.5 + random.gauss(0, 0.5)))
    return home_goals, away_goals


def generate_season(start_date, rows):
    """Generate one season of matches."""
    teams = list(TEAMS)
    current_date = start_date

    for round_num in range(1, 35):  # 34 rounds
        random.shuffle(teams)
        pairs = [(teams[i], teams[i+1]) for i in range(0, len(teams)-1, 2)]

        for home, away in pairs:
            hs_strength = STRENGTH[home]
            as_strength = STRENGTH[away]
            diff = hs_strength - as_strength
            hg, ag = simulate_goals(diff)
            rows.append({
                'date': current_date.strftime('%Y-%m-%d'),
                'home_team': home,
                'away_team': away,
                'home_score': hg,
                'away_score': ag,
            })

        current_date += timedelta(days=7)


def main():
    rows = []
    # Generate 3 seasons for more training data
    generate_season(date(1999, 9, 5), rows)
    generate_season(date(2000, 9, 3), rows)
    generate_season(date(2001, 9, 2), rows)

    os.makedirs('data', exist_ok=True)
    path = 'data/serie_a.csv'
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['date', 'home_team', 'away_team', 'home_score', 'away_score'])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} matches → '{path}'")
    print(f"Teams: {len(TEAMS)}")

    # Also generate a prediction batch CSV
    batch_path = 'data/predict_batch.csv'
    with open(batch_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['home_team', 'away_team'])
        writer.writeheader()
        for home, away in [
            ('Juventus', 'Inter'),
            ('AC Milan', 'Roma'),
            ('Lazio', 'Napoli'),
            ('Chievo', 'Juventus'),
            ('Inter', 'Fiorentina'),
        ]:
            writer.writerow({'home_team': home, 'away_team': away})
    print(f"Generated prediction batch → '{batch_path}'")


if __name__ == '__main__':
    main()
