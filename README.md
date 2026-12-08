# Elephant GDN

Code and evaluation records for *What Verified Replay Changes in the Recurrent Memory of a Hybrid Language Model*. The experiments compare continued verifier RL, full-attention replay and replay under mixed attention. A state-swap test measures whether the model uses a donor’s hidden operand. A separate free-response test grades the answer the model submits.

## Reproduce the main results

Run from the repository root with Python 3.12. The first command needs only the standard library.

```sh
python3 analysis/audit.py
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python analysis/swap_intervals.py
python analysis/figures.py
```

The audit checks 5,184 state swaps and 10,368 ASDiv generations against the recorded scores for seeds 311, 577 and 811. It reports the mixed versus full-only donor contrast, the worst-case grading bounds, and each selector’s paired wins and losses against the strongest fixed cache. `swap_intervals.py` checks the point estimates and one-sided bootstrap limits for the 64-source replication and both wording sensitivities. `figures.py` writes `analysis/swap-sources.pdf` and `analysis/routing-disagreement.pdf`.

To check the tables from generated tokens, download the two tokenizer files from the pinned Olmicro release. No model weights are needed for this check. [Olmicro-810M snapshot](https://huggingface.co/allenai/olmicro-810m-base/tree/20b0f7e2f60945e1c301a59587f093e934395854)

```sh
mkdir -p runs/tokenizer
model_url=https://huggingface.co/allenai/olmicro-810m-base/resolve/20b0f7e2f60945e1c301a59587f093e934395854
curl -fL "$model_url/tokenizer.json" -o runs/tokenizer/tokenizer.json
curl -fL "$model_url/config.json" -o runs/tokenizer/config.json
python analysis/regrade.py runs/tokenizer
```

The regrader checks both file hashes, decodes the original response IDs, checks each extracted answer against the generation log and compares every row with the published CSVs. The third CSV uses recorded masked judgments of mathematical correctness. Those judgments came from one AI-assisted pass. This check reproduces the reported grades. Independent grader agreement remains unmeasured.

## Code map

| Directory | Contents |
| --- | --- |
| `analysis/` | Paired panels, generated responses, frozen selector decisions, scores, protocols and figure scripts |
| `workers/` | Frozen worker manifests, historical source variants and a command to reconstruct each run directory |
| `elephant-gdn-main/src/gdnrl/` | Model, attention masking, inference engine, rewards and GRPO training |
| `elephant-gdn-main/paper/experiments/` | Olmicro study code, dataset builders, intervention workers and original scorers |
| `elephant-gdn-history/` | Cache selectors, head interventions, blinded grading and later Falcon and Olmicro pilots |

The two original checkout names are part of the path layout used by the historical study scripts. Training and fresh generation require external model weights and study inputs. The run guide distinguishes the checks available from this release from the runs that require a saved training checkpoint or dataset archive. [Run guide](REPRODUCING.md) · [Third-party notices](THIRD_PARTY.md)
