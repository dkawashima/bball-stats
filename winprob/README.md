# Real-time college basketball win probability

A service that polls ESPN's scoreboard every 20 s and serves a home-team win
probability for each men's Division I game.

| File | What it does |
|---|---|
| `winprob/espn.py` | The data feed (undocumented API; replace here if it breaks) |
| `winprob/model.py` | Score, clock and spread to probability |
| `winprob/train.py` | Backfills past games and fits a logistic regression |
| `winprob/service.py` | Poller and API: `/games`, `/games/{id}`, `/health` |
| `infra/`, `deploy.sh` | AWS: ECR and one Fargate task |

## Run locally

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements-dev.txt
    python -m pytest
    uvicorn winprob.service:app          # http://localhost:8000/games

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

- Possession, fouls and timeouts are not model inputs.
- History is in memory and is lost on restart.
- No alerting if the feed stops; check `seconds_since_poll` on `/health`.
