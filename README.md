# Buckshot Roulette — Self-Play RL Edition

A complete, single-file browser game of *Buckshot Roulette* with AI opponents trained from scratch through self-play reinforcement learning — plus the full PyTorch training stack, CFR / ablation experiments, and research notes behind it.

**[▶ Play now](index.html)** — download `index.html` and open it in any modern browser. No server, no build step, no dependencies (1.4 MB, all weights and sound synthesis are inlined).

![Start screen (desktop)](docs/screenshots/desktop-start.png)
![Start screen (mobile)](docs/screenshots/mobile-start.png)
![Result panel](docs/screenshots/result-panel.png)

> The game UI is in Chinese (the original *恶魔轮盘* interface); the code, models and this README are documented in English.

---

## What's inside

### The game
- **Four game modes**: Watch AI vs AI, You vs AI, You vs Heuristic, and a 3-player free-for-all (you + Gen4 + Gen0).
- **Custom tables for 2–5 players**: assign each seat to Human, New Gen (Gen4), Old Gen (Gen0), Heuristic, Random, or an External Agent.
- **Two rule sets**: *Classic* and *Official* (differences in reload trigger, turn hand-off after reload, and saw consumption).
- **9 items**: Handsaw, Magnifier, Cigarette, Beer, Handcuffs, Burner Phone, Inverter, Expired Medicine, Adrenaline.
- **Fair targeting option** to remove seat-order bias in multiplayer games (seat win-rate spread reduced from 67.6 pp to 7.6 pp over 600 games).
- **Procedural visuals & audio**: cellar table scene rendered in CSS/canvas, eight synthesized Web Audio sound effects — no image or audio files needed at runtime.
- **Mobile-ready** responsive layout, keyboard shortcuts, match export as JSON, and a local bridge for plugging in any OpenAI-compatible LLM as a player.

### The AI
All opponents in the browser are plain MLPs (no RNN) running a hand-written forward pass in JavaScript; the weights are exported from PyTorch as fp16 and inlined as base64.

- **Algorithm**: A2C (Actor-Critic) with parameter-sharing self-play. Each seat only observes its own legal information — no information leaks.
- **Observation**: 33-dimensional raw vector (HP, 7 shell slots, 9 item slots per player, saw/cuff/turn flags) — no hand-engineered probabilities.
- **Generational evolution**: `evolve.py` freezes the previous generation as the opponent and trains the next one against it, avoiding the red-queen effect of pure self-play. In a 4-generation run (3,000 episodes per generation), win rate vs. the heuristic opponent climbed from 0.750 to 0.837.
- **Known self-play blind spot & fix**: pure self-play never learned to shoot itself on a known blank (its most valuable move). Behavior-cloning pretraining and mixed opponents failed; an *anchored BC regularizer* over known-shell states (λ = 0.3) taught the behavior, after which the model shoots itself on 95.7% of known-blank, un-sawed states instead of 0%.
- **Official-rules Gen6 weights**: a 192×2 MLP trained on the official rule set; bundled alongside the Gen4 and Gen0 weights used in the browser.

The exact experiment history (25+ tracked iterations, ablations, CFR/MCCFR attempts, evaluation methodology) is preserved in [`docs/zh-CN/`](docs/zh-CN/).

---

## Rules

- Both sides start at **7 HP**; item belt holds up to 4 items.
- Each reload loads **3–7 shells** (at least one live and one blank), in random order.
- **Shooting**: live shell = 1 damage (2 with Handsaw armed); blank = 0 damage.
- **Shooting yourself with a blank keeps your turn**; all other shots pass the turn.
- A cuffed opponent skips their next turn. HP reaching zero loses.

| Item | Effect |
|---|---|
| Handsaw | Next live shot deals 2 damage (consumed on a live shot) |
| Magnifier | Privately inspect the next shell |
| Cigarette | Recover 1 HP (up to 7) |
| Beer | Eject the next shell without firing |
| Handcuffs | Target skips their next turn (once per round) |
| Burner Phone | Reveal a random shell position |
| Inverter | Flip the current shell (live ↔ blank) |
| Expired Medicine | 50%: +2 HP, 50%: −1 HP |
| Adrenaline | Steal an item from an opponent |

In multiplayer, the engine also offers a "fair targeting" scoring rule: `(7 − hp) * 1.0 + items * 0.8 + noise * 1.6`, which avoids the deterministic "focus the lowest HP" rule that made seat order dominate outcomes.

---

## Repository layout

```
index.html               Playable single-file build (open in browser)
page_template.html       Source template for the page (HTML/CSS/JS)
scene_block.js           Scene / canvas rendering block used by the template
build_page.py            Inline weights + metadata into page_template.html -> index.html

game.py                  Rule engine + 33-dim observation encoder (no dependencies)
agent.py                 Actor-Critic network (shared trunk + policy/value heads)
opponents.py             Random / heuristic baselines
train.py                 A2C self-play training loop
train_vec.py             Vectorized A2C with GAE + potential-based shaping
evolve.py                Generational adversarial training
export_weights.py        Export PyTorch checkpoint -> base64 fp16 weight files
play.py                  Command-line human vs AI
view.py                  Desktop visualiser for watching AI games
plot.py                  Plot learning_curve.csv to PNG
agent_bridge.py          Local bridge: external seat backed by any OpenAI-compatible LLM
llm_bridge.py            Local bridge with file-based protocol (arena/)
ablate.py, solver*.py, mccfr*.py, cfr_freegame.py, ...   Experiment scripts

weights_old.txt          Gen0 weights (base64 fp16)
weights_new.txt          Gen4 weights
weights_big.txt          Larger 192-wide model
weights_gen6.txt         Gen6 weights (official rules)
weights_meta*.json       Network shapes / metadata for each weight file

arena/README.md          Protocol for external agents and local bridges
docs/screenshots/        Screenshots used in this README
docs/zh-CN/              Full research notes & experiment logs (Chinese)
```

---

## Quick start

### Play

Open `index.html` in a browser. Append `#mode=ai`, `#mode=heu` or `#mode=tri` to the URL to jump straight into a mode.

### Train from scratch

```bash
pip install -r requirements.txt        # CPU-only PyTorch is enough (~50k parameters)

python game.py                         # rule self-check
python train.py --episodes 20000 --out runs/selfplay-20k
python plot.py runs/selfplay-20k
python view.py --model runs/selfplay-20k/agent.pt --opp heuristic   # watch it play

# generational training
python evolve.py --gens 4 --episodes 3000 --init runs/selfplay-20k/agent.pt --out runs/evolve
```

### Rebuild the web page

```bash
python export_weights.py --model runs/evolve/gen_4.pt --out weights_new.txt --meta-out weights_meta.json
python build_page.py
```

`build_page.py` expects `weights_old.txt`, `weights_new.txt`, `weights_big.txt`, `weights_gen6.txt` and their `weights_meta*.json` files in the repository root, and writes `index.html`.

### External agents (LLM on the table)

- **Manual paste**: choose *External Agent* as a seat; the page pauses and shows the state JSON, and you paste an action back.
- **Local bridge**: `python agent_bridge.py --key <API_KEY> --model <MODEL> --base-url <BASE_URL> --page index.html`, then open `http://127.0.0.1:8765/`. Works with any OpenAI-compatible endpoint (Volcengine Ark, OpenAI, DeepSeek, local vLLM/Ollama). The bridge uses only the Python standard library.
- **File-based protocol** (`llm_bridge.py` + `arena/`): the page POSTs the full state, the bridge writes `arena/pending.json`, waits for `arena/reply.json`, and logs `(obs, legal, action)` to `arena/traj.jsonl` for imitation learning. See [`arena/README.md`](arena/README.md).

---

## Research notes (Chinese)

The long-form write-ups, kept in their original language:

- [`docs/zh-CN/history-index.md`](docs/zh-CN/history-index.md) — index of 14 research log entries
- [`docs/zh-CN/research-log.md`](docs/zh-CN/research-log.md) — full AI research log
- [`docs/zh-CN/experiment-results-2026-12-05.md`](docs/zh-CN/experiment-results-2026-12-05.md)
- [`docs/zh-CN/experiment-ai-strength-2026-12-06.md`](docs/zh-CN/experiment-ai-strength-2026-12-06.md)
- [`docs/zh-CN/survey-selfplay-blindspots-2026-12-05.md`](docs/zh-CN/survey-selfplay-blindspots-2026-12-05.md)

---

## Credits & disclaimer

- Rules follow a teaching adaptation used in [CS 463G/663 HW6](https://functionadvanced.github.io/CS_463G_663/homeworks/hw6.html); the engine here is an original implementation written from scratch.
- Inspired by *Buckshot Roulette* by Mike Klubnika. This is a non-commercial, fan-made educational project and is not affiliated with or endorsed by the original author. No source code, art, audio or other assets from the original game are used. See [`NOTICE.md`](NOTICE.md) for the full attribution and takedown policy.
- Fonts are loaded from an external stylesheet when online; the game remains fully playable offline.

## License

[MIT](LICENSE)

