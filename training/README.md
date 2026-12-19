# How Kylmaro-PlanC-u280 was trained

This is the code Kylmaro used to keep training [Superbaaaaber's Plan C model](https://github.com/Superbaaaaber/Attention-is-all-you-in-ClashRoyale-need) inside [crforge](https://github.com/voonhous/crforge), an open Clash Royale simulator. The method is self-play with PPO on one deck (Evo Furnace, Hero Electro Wizard, Evo Battle Ram, Giant Skeleton, Bandit, Lumberjack, Heal Spirit, Arrows) against over 900 others.

**It is shared so you can read and check it. It is not a one-click trainer.** It was written for one PC (two AMD cards, WSL2 with ROCm) and has not been tried from this folder on another one.

Result after about 7 hours: 63.9% of 2,000 simulator exam games won, against 56.6% for the original model.

| File | What it does |
|---|---|
| `train.py`, `learner.py` | The learning step |
| `actor_main.py`, `rollout.py`, `frames.py` | Play the practice matches |
| `league.py` | Picks opponents: itself, older versions and the original |
| `exam.py`, `compare_exams.py`, `gate.py`, `supervise.py` | Test new versions against the best one, and go back if they got worse |
| `config_main.json` | The run that made u280 |
| `config_24h.json` | The longer follow-up run |
| `data/` | The decks used |

To try it you need Linux or WSL, PyTorch for your card, and crforge built in `/opt/crforge`. The configs expect this project at `/kylmaro-ai` (for example `sudo ln -s "/mnt/c/Kylmaro AI" /kylmaro-ai`), and the `.sh` files expect Python in `/opt/evolj-venv`. `config_24h.json` also names an in-between version (`u120`) that is not shared.
