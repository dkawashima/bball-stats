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
| `winprob/feeds.py` | Live plays from ESPN and Kalshi, and Kalshi's order books |
| `winprob/fastcast.py` | ESPN's push feed (WebSocket) |
| `winprob/recorder.py` | Records live plays and prices |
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

When a regular is out or back, `matchup.available()` compares tonight's starters with
the lineup behind the team's results so far. Closing lines leave out a small part of what
a missing star is worth, so `use_line()` adds it (`MISSING` in `strength.py`).

## How the model works

1. **Before the game**, a ridge regression on final scores rates every team,
   using only earlier days. The rating gap plus home court (none on neutral
   courts) is the expected margin. Where there is a closing betting line, the
   line is used instead, and the model also sees how far it is from our own number.
   Live, Kalshi's price at tip-off takes the line's place.
2. **At every play**, a random-walk formula turns margin, time left and expected
   margin into a starting probability.
3. **Five LightGBM models** correct that starting point and are averaged. Every
   play is scored from both benches, so swapping the teams gives exactly the
   opposite answer.

The inputs are listed at the top of `features.py`. Test results for the shipped
model are in `models/model.json`. Training and tests use only games between two
Division I teams. Ratings use every result.

### Second win model

`winprob/deep.py` (files in `models/deep/`) averages three tree models with a
network that reads every play in order, and in the last five minutes mixes in a
table of how possessions finish games. It adds how the possession began (basket,
steal, dead ball, rebound), the seconds left on the shot clock, what the last
possession scored, the possession arrow, and the box score so far. It was trained on
2015-16 to 2024-25. On two unseen seasons (trained only on earlier ones) its
Brier score was 0.12837, against 0.12843 for the first model's recipe: a small gain overall,
most of it in the last 15 seconds and in overtime. The live service still shows the
first model. The training scripts for this one are not in the repository yet.

## Record live games

    python -m winprob.fastcast      # can this machine reach ESPN's push feed?
    python -m winprob.recorder      # writes data/live/<league>-<date>.jsonl

Plays come from Kalshi: its live score, checked twice a second, then its
play-by-play. ESPN adds substitutions and timeouts. ESPN and NCAA.com also fill in
when Kalshi has no plays or falls behind, and are recorded to compare delays. In
men's games it also records order books every second and every trade.
With a read-only Kalshi API key it hears every price change and trade as it happens
(`python -m winprob.stream` tests the key). It has no code to place an order. The paper-trading rules and the
simulator (`trader.py`, `simulate.py`) are kept out of this public repository.

## Train

    git clone --depth 1 https://github.com/JackLich10/gamezoneR-data ../../gamezoneR-data
    for kind in plays cities boxes; do
      python -m winprob.download $kind 2021 2022 2023 2024 2025 2026
    done
    python -m winprob.lines --espn ../../espn --last 2026     # closing betting lines
    python -m winprob.train --first 2015 --last 2025 --old ../../gamezoneR-data \
      --espn ../../espn

A season is named by the year it starts in. `--espn` is a folder with the season
files `play_by_play_`, `player_box_` and `mbb_schedule_<year>.parquet`
from [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data/releases),
which name a season by the year it ends in. The downloads take a few hours the
first time and are cached in `data/`. Training needs about 12 GB of memory. The
number of trees is chosen by cross-validation on seasons before the last; the last
season is only used as the test. The shipped model is then refit on every season.
During the season, run this each morning to bring team ratings and player usage up
to yesterday without retraining (about a minute):

    python -m winprob.refresh --espn ../../espn

Once a season ends, add what Division II players did, so the ones who move up are
rated from their first game (`models/lower_players.json`):

    python -m winprob.transfers --season 2026

No input may use anything that happened later. Two tests hold that:
`test_no_input_depends_on_later_plays` and `test_pregame_numbers_ignore_later_games`.

## Deploy to AWS

Nothing needs installing: it all runs in the AWS website.

1. Create an account at https://aws.amazon.com (needs a card and a phone).
   Choose the **Paid plan** if this should keep running: a Free plan account
   closes when its credits run out or after 6 months. Turn on two-step sign-in
   (MFA) for it.
2. In **Billing > Budgets**, make a monthly budget of $60 with an email alert.
3. Set the region (top right) to **US East (N. Virginia)** and open
   **CloudShell** (the `>_` icon in the top bar).
4. Find your own IP at https://checkip.amazonaws.com in your browser, then:

       git clone -b claude/magical-bohr-jkfpba https://github.com/dkawashima/bball-stats
       cd bball-stats/winprob
       ./cloudshell.sh <your-ip>/32

   Type `yes` each time Terraform shows its plan. To paper trade as well, first
   use CloudShell's **Actions > Upload file** for `trading-bot-private.tar.gz`,
   then `tar xzf ~/trading-bot-private.tar.gz -C ..`.
   For Kalshi's live prices, create a **read-only** API key on Kalshi's account page,
   upload its file the same way and run `./kalshi_key.sh ~/<file>` before
   `./cloudshell.sh`. It is stored encrypted in your AWS account. Never put it in
   this repository.
5. It prints the API's address and the command that shows whether ESPN's push
   feed connected.

It costs roughly $50 a month running all the time: about $36 for the recorder,
$9 for the API and $7 for two public IP addresses, plus a little storage. Keep
`infra/terraform.tfstate`: Terraform needs it to change or remove anything, and
CloudShell deletes files 120 days after your last visit.

With Docker, Terraform and AWS credentials on your own computer, run
`./deploy.sh <your-ip>/32` instead.

This runs two things: the API, and the recorder, which saves its files to a
private S3 bucket. Outbound traffic is open, which ESPN's push feed needs (port
9573). `deploy.sh` ends with the command that shows whether it connected. Add
`-var recording=0` to stop only the recorder.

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
