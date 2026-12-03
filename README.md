# IndicBridge

Cross-lingual multistage LoRA fine-tuning of Whisper (base, 74M; see PLAN.md §5 for why not small) for Hindi, Marathi, Kannada and Odia.
The question: does a pivot language help **because it is related** to the target, or just because it adds data?

- **Plan, design changes and the defects fixed from Build Manual v2:** [PLAN.md](PLAN.md)
- **Shared-file ownership and checksum:** [CONTRACT.md](CONTRACT.md)

## At a glance

whisper-base with LoRA (1.18M trainable parameters, 1.6% of the model). Two pivots with the same budget: **Hindi** (related) and **English** (unrelated control), 45 h and 2,000 steps each. Three targets: Marathi and Odia (Indo-Aryan) and Kannada (Dravidian), 15 h and 1,000 steps each. Two test sets (FLEURS, Kathbath; 600 clips each), paired-bootstrap 95% intervals, 25 runs on one Apple M4.

| Target | Test set | Direct | Hindi → target | English → target | Hindi gain (95% CI) |
|---|---|---:|---:|---:|---:|
| Marathi | FLEURS / Kathbath | 63.4 / 67.1 | **60.3 / 63.7** | 63.3 / 68.3 | +3.1 [2.2, 4.1] / +3.5 [2.0, 5.2] |
| Odia | FLEURS / Kathbath | 74.5 / 64.9 | **71.4 / 63.0** | 74.5 / 65.6 | +3.1 [2.2, 4.1] / +1.9 [0.7, 3.2] |
| Kannada | FLEURS / Kathbath | 66.3 / 73.0 | **65.2 / 72.2** | 67.7 / 74.2 | +1.1 [0.1, 2.3] / +0.8 [−0.4, 2.0] |

WER (%) after normalization; lower is better. Zero-shot whisper-base is above 100% WER on every language. The Hindi pivot helps all three targets; the equal-size English pivot gives no significant gain, and Hindi beats English in all six target and test-set pairs (every interval excludes zero). So the gain is not explained by extra data alone, though domain and script confounds mean we do not claim relatedness is the only cause. Odia is limited by Whisper's tokenizer (3.09 tokens per letter), not by which borrowed language token it uses.

## The offline demo

Everything below runs on the laptop with Wi-Fi off: MLX models (fp16, 144 MB) transcribe 17 to 31 times faster than real time.

**Home page.** Pick a language, play a real test clip, or record your own speech.
![Home page of the IndicBridge demo](docs/screenshots/01-home.png)

**A test clip through every model.** The reference against zero-shot, direct, Hindi → Odia and English → Odia outputs, with word errors marked and each model's WER and CER.
![A typical Odia test clip transcribed by every model](docs/screenshots/02-test-clip.png)

**Why Odia is hard.** Whisper has no Odia language token, and its tokenizer splits almost every Odia letter into single bytes.
![Whisper's tokens for one Odia sentence](docs/screenshots/03-odia-tokens.png)

**Results.** WER saved over direct training by each pivot, with 95% intervals; switch test set (FLEURS, Kathbath) and metric (words, letters).
![Transfer gains with confidence intervals](docs/screenshots/04-results.png)

**The bench.** Any of the 600 test clips, every model lined up against the reference, plus live MLX transcription in fp16 or 4-bit (the last row was run live).
![The bench: any test clip, every model, errors marked](docs/screenshots/05-bench.png)

**The presentation deck**, served by the same server at `/deck`.
![Title slide of the HTML deck](docs/screenshots/06-deck.png)

**Run it** (after the setup below; data and models are not in the repository):

```bash
.venv/bin/python demo/server.py      # prints nothing while running; open http://127.0.0.1:8000, stop with Ctrl+C
```

## Setup (macOS, Apple Silicon)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned; never `pip install --upgrade`
hf auth login                            # then accept the terms on the HF pages of
                                         # ai4bharat/IndicVoices and ai4bharat/Kathbath
python src/normalize.py                  # self-test + checksum (must match CONTRACT.md)
```

## Pipeline

```bash
python src/bench.py                                  # measures this machine, writes config.json

# data (≈15 GB downloaded, ≈9 GB kept)
python src/data_prep.py train --language hindi   --hours 45
python src/data_prep.py train --language english --hours 45 --max_per_speaker 120
for L in marathi kannada odia; do python src/data_prep.py train --language $L --hours 15; done
for L in hindi marathi kannada odia; do python src/data_prep.py test --language $L; done

# every experiment, resumable, keeps the Mac awake
caffeinate -dimsu python src/run_queue.py
python src/run_queue.py --dry                         # what is done, ready, blocked

python src/analysis.py                                # tables in results/tables/
```

## Offline demo (for the viva)

```bash
pip install -r requirements-demo.txt                 # MLX, FastAPI (Apple Silicon only)
python deploy/build_models.py                         # zero-shot + every finished run -> mlx_models/ (fp16 and 4-bit)
cd demo/web && npm install && npm run build && cd ../..
python demo/server.py                                 # open http://127.0.0.1:8000, then turn Wi-Fi off
```

The page reads only `data/`, `results/` and `mlx_models/`; nothing leaves the Mac. Re-run
`build_models.py` as runs finish and the demo picks the new models up on refresh. Dev mode with hot
reload: `npm run dev` in `demo/web` (proxies `/api` to the server).

## Layout

| Path | What |
|---|---|
| `src/normalize.py`, `src/evaluate.py` | scoring contract: NFC, danda, digits, tags; WER/CER raw, clean and Whisper-normalized; script validity |
| `src/data_prep.py` | seeded, speaker-capped sampling from IndicVoices / LibriSpeech; FLEURS test and Kathbath valid as test sets |
| `src/train_lora.py` | one training loop for direct and multistage runs (MPS or CUDA), resumable |
| `src/eval_model.py` | zero-shot and adapter evaluation with identical greedy decoding |
| `src/experiments.py`, `src/run_queue.py` | the grid and the runner |
| `src/analysis.py` | gains with paired bootstrap CIs, interaction, normalization, fertility |
| `deploy/build_models.py` | merge LoRA → MLX fp16 / 4-bit, writes `mlx_models/manifest.json` |
| `demo/server.py`, `demo/store.py` | local API: clips, scored outputs with word alignment, live MLX transcription, results with bootstrap CIs |
| `demo/web/` | the demo UI (Vite + React + Tailwind v4, shadcn layout); the orb is `src/components/ui/ai-thiking-orb-and-input.tsx` |
| `results/` | `results_master.csv`, per-utterance outputs in `raw/`, tables |
