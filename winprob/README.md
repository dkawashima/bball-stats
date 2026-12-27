# Real-time college basketball win probability

A service that polls NCAA.com every 20 s and serves a home-team win probability
after every play of each men's Division I game.

| File | What it does |
|---|---|
| `winprob/ncaa.py` | NCAA.com data feed (undocumented; fix here if it breaks) |
| `winprob/features.py` | Play-by-play to model inputs: margin, time, possession, fouls, expected margin |
| `winprob/model.py` | The set of LightGBM models |
| `winprob/ratings.py` | Team ratings from CSV files |
| `winprob/strength.py` | Team ratings built from past results |
| `winprob/download.py` | Cached download of past seasons |
| `winprob/train.py` | Fits and tests the model |
| `winprob/service.py` | Poller and API: `/games`, `/games/{id}`, `/health` |
| `infra/`, `deploy.sh` | AWS: ECR and one Fargate task |

## Run locally

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements-dev.txt
    python -m pytest
    uvicorn winprob.service:app          # http://localhost:8000/games

## Pregame strength

**Evan Miya win probabilities** (preferred): save them as
`models/ratings/pregame-<anything>.csv` with columns
`date,home,away,home_win_prob`. They are turned into an expected margin, so
the model's tip-off probability will be close to them but not identical. Training needs them for past games, and live use needs today's.

**Ratings**, for games without a probability:
Put KenPom or Evan Miya CSV exports in `models/ratings/`, one snapshot per date,
for example `kenpom-2026-01-05.csv`. Training uses the latest snapshot dated
before each game, so weekly snapshots through the season work well. The files
are git-ignored but are copied into the Docker image. For live games, add a
fresh snapshot and redeploy. Without these files, the
model uses its own ratings from past results.

## Train

    python -m winprob.train --first 2021 --last 2025

A season is named by the year it starts in. This downloads every result and all
available play-by-play (slow the first time, then cached in `data/`), then:

1. builds team ratings from final scores, each game rated only on earlier results;
2. trains five LightGBM models on every play and averages them, with the number
   of trees chosen by cross-validated Brier score;
3. tests on the last season, which that training never saw;
4. refits on all the seasons, tests again on any later games, and writes the
   shipped model to `models/`.

NCAA has little play-by-play before 2024-25, so older seasons mostly
contribute results. Rerun during the season to refresh the team ratings.

## Deploy to AWS

    ./deploy.sh "$(curl -s https://checkip.amazonaws.com)/32"

Only that IP can reach the API (plain HTTP). The task's IP changes when it is
redeployed. It costs money while it runs; stop the task with
`terraform -chdir=infra apply -var running=0 -var allowed_cidr=<ip>/32`, or
remove everything with `terraform -chdir=infra destroy -var allowed_cidr=<ip>/32`.
Terraform state is stored locally in `infra/`.

## Not done yet

- Live period and clock text has not been checked against a game in progress.
- Neutral-site games still get the home-court edge.
- Timeouts left are not a model input. Possession is worked out from play text
  and is sometimes unknown or wrong.
- No alerting if the feed stops; check `seconds_since_poll` on `/health`.
