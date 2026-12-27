# Real-time college basketball win probability

A service that polls NCAA.com every 20 s and serves a home-team win probability
after every play of each men's Division I game.

| File | What it does |
|---|---|
| `winprob/ncaa.py` | NCAA.com data feed (undocumented; fix here if it breaks) |
| `winprob/gamezone.py` | Older play-by-play from the public gamezoneR-data set |
| `winprob/download.py` | Cached downloads of past seasons |
| `winprob/strength.py` | Team ratings from final scores, refit daily |
| `winprob/playtext.py` | Turns every play-by-play wording into one |
| `winprob/possession.py` | Possession, shot clock and free throws to come |
| `winprob/lineups.py` | Who is on the floor and how much they usually play |
| `winprob/ratings.py` | Optional KenPom or Evan Miya numbers from CSV files |
| `winprob/features.py` | Play-by-play to model inputs |
| `winprob/dataset.py` | Joins everything into training rows |
| `winprob/model.py` | The set of LightGBM models |
| `winprob/train.py` | Trains, tests and saves the model |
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

## How the model works

1. **Before the game**, a ridge regression on final scores rates every team,
   using only earlier days. The rating gap plus home court (none on neutral
   courts) is the expected margin.
2. **At every play**, a random-walk formula turns margin, time left and expected
   margin into a starting probability.
3. **Five LightGBM models** correct that starting point and are averaged. Every
   play is scored from both benches, so swapping the teams gives exactly the
   opposite answer.

The inputs are listed at the top of `features.py`. Test results for the shipped
model are in `models/model.json`. Training and tests use only games between two
Division I teams. Ratings use every result.

## Train

    git clone --depth 1 https://github.com/JackLich10/gamezoneR-data ../../gamezoneR-data
    for kind in plays cities boxes; do
      python -m winprob.download $kind 2021 2022 2023 2024 2025 2026
    done
    python -m winprob.train --first 2021 --last 2025 --old ../../gamezoneR-data

A season is named by the year it starts in. The downloads take a few hours the
first time and are cached in `data/`. NCAA has little play-by-play for 2021-22
to 2023-24, so those seasons mostly use gamezoneR-data, which leans toward
bigger programs. The number of trees is chosen by cross-validation on seasons
before the last; the last season is only used as the test. The shipped model is
then refit on every season. Rerun during the season to refresh team ratings and
player usage.

## Deploy to AWS

    ./deploy.sh "$(curl -s https://checkip.amazonaws.com)/32"

Only that IP can reach the API (plain HTTP). The task's IP changes when it is
redeployed. It costs money while it runs; stop the task with
`terraform -chdir=infra apply -var running=0 -var allowed_cidr=<ip>/32`, or
remove everything with `terraform -chdir=infra destroy -var allowed_cidr=<ip>/32`.
Terraform state is stored locally in `infra/`.

## Not done yet

- Live period and clock text has not been checked against a game in progress.
- Injuries and other absences are only noticed once a lineup takes the floor.
- Possession and the shot clock are estimated from play text: the feed has
  neither. A made free throw only shows up when the score changes.
- No alerting if the feed stops; check `seconds_since_poll` on `/health`.
