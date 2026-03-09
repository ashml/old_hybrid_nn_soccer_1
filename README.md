# ⚽ Hybrid Soccer Match Predictor

Implementation of the paper:  
**"A New Model to Forecast the Results of Matches Based on Hybrid Neural Networks in the Soccer Rating System"**  
Cheng et al., ICCIMA'03

---

## Architecture

```
Input Features (14-dim)
       │
       ├──► LVQ Net  ──► Class {1=stronger, 2=matched, 3=weaker}
       │         (coarse stage)
       │
       └──► Select BP Net ──► [Stronger BP | Matchable BP | Weaker BP]
                 (fine stage)     per team × 3 nets

Final probability = combine(Op(Team_A), Op(Team_B)) / 2
```

### Features (7 per team, 14 total)

| Feature | Description |
|---------|-------------|
| `win_ratio` | wins / games_played |
| `draw_ratio` | draws / games_played |
| `lose_ratio` | losses / games_played |
| `avg_goals` | average goals scored |
| `avg_lose` | average goals conceded |
| `morale` | 3×result(n-1) + 2×result(n-2) + 1×result(n-3) |
| `home_away` | 1.0 = home, 0.5 = away |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate sample data (or use your own CSV)
```bash
python generate_data.py
```

### 3. Train the model
```bash
python train.py --data data/serie_a.csv --epochs 500
```

### 4. Predict matches (CLI)
```bash
# Single match
python predict.py --data data/serie_a.csv --match "Juventus vs Inter"

# Batch from CSV
python predict.py --data data/serie_a.csv --batch data/predict_batch.csv

# Interactive mode
python predict.py --data data/serie_a.csv --interactive
```

### 5. Start the REST API
```bash
python app.py
```

---

## REST API Endpoints

### `GET /`
Health check.

### `GET /teams`
List all teams the model knows about.

### `POST /predict`
Predict a single match.

**JSON body:**
```json
{
  "home_team": "Juventus",
  "away_team": "Inter",
  "home_stats": {
    "wins": 12, "draws": 4, "losses": 2,
    "goals_scored": 35, "goals_conceded": 15,
    "recent_results": ["win", "win", "draw"]
  },
  "away_stats": {
    "wins": 10, "draws": 5, "losses": 3,
    "goals_scored": 28, "goals_conceded": 18,
    "recent_results": ["win", "lose", "win"]
  }
}
```

**Response:**
```json
{
  "home_team": "Juventus",
  "away_team": "Inter",
  "win_prob": 0.4821,
  "draw_prob": 0.2943,
  "lose_prob": 0.2236,
  "prediction": "win",
  "lvq_class": 1,
  "lvq_label": "home_stronger"
}
```

### `POST /predict/batch`
Upload a CSV file with columns `home_team, away_team`.

```bash
curl -X POST http://localhost:5000/predict/batch \
     -F "file=@data/predict_batch.csv"
```

### `POST /train`
Retrain from a CSV file.

```bash
curl -X POST "http://localhost:5000/train?epochs=500&hidden=15" \
     -F "file=@data/serie_a.csv"
```

### `GET /model/info`
Model metadata.

---

## Input CSV Format

```csv
date,home_team,away_team,home_score,away_score
2001-09-02,Juventus,Inter,2,1
2001-09-02,AC Milan,Roma,1,0
...
```

The `date` column is optional but recommended for chronological ordering.

---

## Comparison with Paper Results

| Model | Accuracy (paper) |
|-------|-----------------|
| **Hybrid ANN (ours)** | **~52.6%** |
| Elo model | ~47.7% |
| Goal ratio compare | ~49.0% |
| Latest 6 match results | ~44.7% |

> Results reproduce Figure 3 from the paper on Italian Serie A 2001-2002 data.
