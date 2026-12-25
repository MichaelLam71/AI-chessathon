<div align="center">

# Chess Engine for AI Chessathon

**A chess engine in Python that evaluates positions with a neural network trained on 50 million positions**

</div>

Built in about a week by a team of two for [AI Chessathon](https://aichessathon.com), a chess engine competition. Our engine got a position and the time left on its clock, and had to return a move, with a 50 MB limit on the submission.

## Results

Games against the two strongest practice bots that came with the competition starter:

| Opponent | Won | Drawn | Lost |
|---|:---:|:---:|:---:|
| `minimax` (searches 2 plies ahead) | **20** | 0 | 0 |
| `numba` (the same, but faster) | **19** | 1 | 0 |

<sub>10 seconds per side plus 0.1 seconds per move. 10 openings, each played once as white and once as black.</sub>

**Does the neural network help?** We tested it on 400 positions, using Stockfish to judge each move:

| | Hand-written evaluation | Neural network |
|---|:---:|:---:|
| Picked Stockfish's best move | 34.8% | **39.0%** |
| Picked one of its top three | 58.5% | **63.2%** |
| Average depth searched | 4.4 | **4.9** |

The neural network did better on every measure here, but 400 positions isn't enough to be certain: the gap in best moves is just inside the range that chance could explain (95% confidence interval: -1 to +10 percentage points).

**More data helped.** Going from 5 million to 50 million training positions cut the average loss per move from 85 to 75 centipawns (a pawn is worth 100). That gap is only just statistically significant.

## How it works

```mermaid
flowchart LR
    A["<b>Position</b>"] --> B["<b>Search</b><br/>looks ahead through<br/>possible moves"] --> C["<b>Neural network</b><br/>scores the positions<br/>it reaches"] --> D["<b>Best move</b>"]
```

- **Search.** The engine looks a few moves ahead with alpha-beta search, which skips moves that can't change the result. It searches one level deeper at a time until its time runs out.
- **Evaluation.** A small neural network (NNUE) scores each position. One move only changes a few pieces, so the network updates its last answer instead of starting again. That makes it fast enough to use thousands of times per move.

<details>
<summary><b>Search techniques</b></summary>

- Iterative deepening with aspiration windows
- Principal variation search
- Transposition table, which remembers positions already searched
- Quiescence search, which keeps going until captures are resolved
- Null-move pruning, reverse futility pruning and late move reductions
- Move ordering with killer moves, counter moves and history scores

</details>

<details>
<summary><b>Neural network and training</b></summary>

- **Input:** 768 features (piece type, colour and square), seen from both players' sides
- **Architecture:** 768 -> 256 for each side, joined to 512 -> 32 -> 1, with clipped ReLU
- **Target:** Stockfish's score in centipawns, clipped at ±1500, with Huber loss
- **Data:** 50 million positions chosen from the public [Lichess/fishnet-evals](https://huggingface.co/datasets/Lichess/fishnet-evals) dataset, balanced by game phase and score
- **Running it:** the trained weights are converted to NumPy, so the engine doesn't need PyTorch to play

We also tried features based on the king's position, which did worse, and training on win probability, which squashed the difference between good and winning positions.

Full training steps are in [`NNUE_TRAINING_HANDOFF.md`](NNUE_TRAINING_HANDOFF.md).

</details>

<details>
<summary><b>How we tested it</b></summary>

- 400 fixed positions from openings, middlegames, endgames and tactics, with Stockfish scores for every legal move
- One second per move, with both versions using the same search
- Confidence intervals from resampling the games the positions came from

Full reports are in [`benchmarks/results`](benchmarks/results). They measure move quality on fixed positions, not playing strength.

</details>

## Who did what

- **[Michael Lam](https://github.com/MichaelLam71):** the first alpha-beta engine, the first version of the neural network pipeline (generating data, training, and the fast updating evaluation), speed improvements, and the 50 million position training run
- **[Mohil Garg](https://github.com/MohilGarg):** the advanced search techniques, the public dataset pipeline, the 400-position benchmark, and the regression tests

## Try it

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MichaelLam71/AI-chessathon.git
cd AI-chessathon
uv sync
uv run python -m harness.play --black baselines/minimax            # one game
uv run python -m harness.arena --opponent baselines/minimax        # 20 fast games
```

| File | What it does |
|---|---|
| `agent.py` | the engine: search and time management |
| `nnue_eval.py` | the neural network evaluation |
| `train_nnue.py` | trains the network |
| `prepare_public_nnue.py` | builds the training data |
| `tools/` | benchmarks and comparisons |

## Credits

Built on the [AI Chessathon starter](https://github.com/advitrocks9/aichessathon-starter) by Advit Arora (MIT licence), which provides the `harness/`, the `baselines/` and the submission format.
