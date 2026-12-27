# Real-time college basketball win probability

A service that polls NCAA.com's scoreboard every 20 s and serves a home-team win
probability for each men's Division I game.

| File | What it does |
|---|---|
| `winprob/ncaa.py` | NCAA.com data feed (undocumented; fix here if it breaks) |
| `winprob/model.py` | Score, clock and expected margin to probability |
| `winprob/ratings.py` | Team ratings from CSV files |
| `winprob/train.py` | Backfills past games and fits a logistic regression |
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
`date,home,away,home_win_prob`. The home team's probability at tip-off then
matches that number under the built-in formula; a trained model may differ a
little. Training needs them for past games, and live use needs today's.

**Ratings**, for games without a probability:
Put KenPom or Evan Miya CSV exports in `models/ratings/`, one snapshot per date,
for example `kenpom-2026-01-05.csv`. Training uses the latest snapshot dated
before each game, so weekly snapshots through the season work well. The files
are git-ignored but are copied into the Docker image. For live games, add a
fresh snapshot and redeploy. Without ratings, only home court is used.

## Train

    python -m winprob.train --start 20251103 --end 20260315

Writes `models/model.json`, which the next image build includes. Without it the
service uses a formula-based prior.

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
- Possession, fouls and timeouts are not model inputs.
- History is in memory and is lost on restart.
- No alerting if the feed stops; check `seconds_since_poll` on `/health`.
