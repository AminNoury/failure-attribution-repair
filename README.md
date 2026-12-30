# Failure attribution and repair in LLM-based multi-agent systems

Failure attribution and evaluation stability; recovery and repair in LLM-based multi-agent systems.

**Supervisor:** Dr. Bastanfard  
**Student:** Amin Noury  
Seminar research

| Path | Contents |
|---|---|
| `gap-a-attribution/Automated_FA/` | Question A: agent-level failure attribution and input experiments |
| `gap-b-repair/` | Question B: repair pilot (`pilot/`) and AG2 wiring checks |
| `recount/` | Recounts of saved outputs, without model calls |
| `figures/`, `data/` | Proposal figures and derived results |

## Scope

Raw traces, model outputs, caches and call records are not included. Put API keys in a `.env` file; it is ignored by git.

`Automated_FA` builds on [Agents_Failure_Attribution](https://github.com/ag2ai/Agents_Failure_Attribution). `evaluate.py`, `test_evaluate.py`, `Lib/utils.py` and `Lib/local_model.py` are unchanged from that repository, `inference.py` is modified, and the remaining files were written for this research. The upstream MIT license is in `gap-a-attribution/LICENSE`.

## Question A: failure attribution

Place the Who&When traces from the upstream repository in `gap-a-attribution/Who&When/`.

    cd gap-a-attribution
    pip install -r requirements-lite.txt
    cd Automated_FA
    python exp_identity/perturb.py "../Who&When/Hand-Crafted" exp_identity/data
    python exp_identity/run_identity.py --dry-run

The other commands are described at the top of each file. Some experiments need extra packages such as `scipy` or `google-genai`. `run_ablation.py` and `data_tables.py` also need `hand_crafted_content_filter_scan.csv`, which is not in this repository yet.

## Question B: repair

    pip install -r gap-b-repair/requirements.txt
    cd gap-b-repair/pilot
    python test_handoff.py                 # no API calls
    python handoff.py --mock --tasks 3     # no API calls

## Figures and recounts

    pip install -r requirements.txt
    python figures/plot.py --font-dir PATH_TO_VAZIRMATN_TTF
    python recount/recount_inputs.py --workspace WORKSPACE --output inputs.json

The scripts in `recount/` expect the folder layout of the original research workspace (`cods/...`).

## Data sources and licenses

- [Who&When](https://github.com/ag2ai/Agents_Failure_Attribution): MIT.
- [MP-Bench](https://github.com/yeonjun-in/multi-agent-eval-bench): Adobe Research License. Values derived from it in `data/reference_sensitivity.json` are for non-commercial research only.

License texts are in `data/licenses/`. No license has been chosen yet for the code in this repository.
