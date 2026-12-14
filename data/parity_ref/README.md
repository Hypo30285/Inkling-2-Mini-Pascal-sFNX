# Inkling-2-Mini Parity Reference Dataset (`data/parity_ref/`)

This directory holds the deterministic 50-prompt parity suite (`prompts_50.json`) and optional cached reference dumps used by [`tools/ink_parity_cmp.py`](../../tools/ink_parity_cmp.py) to verify Pure-Pascal `bin/ink_run` against `llama.cpp`.

## Prompt Suite (`prompts_50.json`)
- **50 fixed prompts (`P01`–`P50`)** across 10 balanced categories (5 prompts each):
  - `math`, `code_gen`, `code_debug`, `reasoning`, `structured`, `systems`, `text_ops`, `multilingual`, `boundary_conv` (4-token periodic / short-conv stress), `instruction_qa`
- **Quick 5-prompt smoke subset (`--quick`)**: `P01`, `P06`, `P16`, `P21`, `P41` (1 each from math, code_gen, reasoning, structured JSON, and short-conv boundary).

## Supported Logit & Token Dump Formats
| Extension | Layout |
| --- | --- |
| `.f32` / `.bin` | Raw little-endian `float32` array shaped `[N_steps, vocab_size]` (default `vocab_size = 200058`) |
| `.npy` | Standard NumPy 1D `[V]` or 2D `[N_steps, V]` `float32`/`float64` array |
| `.lgr` | Binary `LGR1` top-K logit records (4B magic `"LGR1"`, `uint32 K`, `int32 n_prompt`, prompt tokens, `int32 n_steps`, per step: `int32 taken`, `float32 lse`, `K x (int32 id, float32 logit)`) |
| `.json` | `{"tokens": [...], "logits": [[...]]}` (dense) or `{"tokens": [...], "steps": [{"token": id, "topk": [[id, val], ...]}]}` (sparse) |
| `.txt` | Comma-separated greedy token IDs (matches `bin/ink_run --dump-tokens`) |

## Usage
```bash
# Offline synthetic validation (0 GPU usage)
python3 tools/ink_parity_cmp.py --self-test

# Offline comparison of dumped reference & candidate directories
python3 tools/ink_parity_cmp.py --compare-dirs data/parity_ref/ref_q4_1 data/parity_ref/cand_q4_1 --quick

# Live isolated GPU run (only when GPUs are free / scheduled)
python3 tools/ink_parity_cmp.py \
  --model /mnt/nvme_storage/models/gguf/Inkling-2-Mini/Inkling-2-Mini-Pascal-GP104-Q4_1.gguf \
  --quick --allow-live-gpu
```
