# Supplementary experiments

[Experiments](experiments.md) · [Datasets](datasets.md) · [Analysis](analysis.md) · **Supplementary**

[Appendix results](#appendix-results) can be recomputed on CPU. For new
predictions, use the [question-state intervention](#question-state-intervention)
for Figure C.9(a) or [Qwen3-VL](#qwen3-vl) for Figures B.4–B.7.

## Appendix results

Run from the repository root in the [Quick Start](../README.md#quick-start)
environment with `source .venv/bin/activate`.

The CPU analysis below recomputes the numerical results behind Figures B.1–B.7 and C.1–C.10. It uses saved binary outcomes, so you can inspect the paired effects without model weights or benchmark images. It prints a CSV with 349 rows, including contrasts and diagnostic conditions. The figure numbers follow the revised manuscript.

```bash
python experiments/supplementary/analyze.py --figure C.9
python experiments/supplementary/analyze.py > appendix.csv
```

For example, among the 100 scenes with question-time image access blocked, the model answered 33 correctly. Replacing the question states in layers 32–63 with those from the allowed condition raised that count to 61. Replacing the filler states gave 33. The unpatched model answered zero in every case, so the baseline is the accuracy of that constant answer.

### What each row measures

| Figure | Model | Inputs and paired comparisons |
| --- | --- | --- |
| B.1 | InternVL3-14B | Direct row groups on 100 synthetic images and a CoT layer × token sweep on 50 images |
| B.2–3 | InternVL3-14B | Description sweeps on 50 images per task and three types of history on 100 images |
| B.4 | Qwen3-VL-32B | 100 images each for balanced counting and TallyQA. Direct on TallyQA uses the separate joint answer-onset run, including the assistant header and decoding. |
| B.5–6 | Qwen3-VL-32B | Descriptions on 50 images per task, then history and question-time access on 100 |
| B.7 | Qwen3-VL-32B | Both stages and all swap arms available on 79 images under Allowed and 91 under Blocked. Each selected self-swap reproduced its original continuation. |
| C.1–2 | Qwen2.5-VL-32B | Response-format controls on synthetic counting and TallyQA, then follow-up and GQA description sweeps under complementary access settings |
| C.3 | Qwen2.5-VL-32B | Same source as [Table 1](analysis.md#fixed-prefix-replay), four paired conditions on 100 images |
| C.4–5 | Qwen2.5-VL-32B | Stage comparison on the 66 images eligible in both arms and prefix categories at 64 tokens on all 100 |
| C.6 | Qwen2.5-VL-32B | Allowed donor rates on 79 paired images. Blocked rates use 88 images with an uninformative prefix. The unrelated-swap controls use 87 and 88 respectively. |
| C.7–8 | Qwen2.5-VL-32B | Extra GQA tasks and lists with or without colors, including a 31-token preface in the longer condition |
| C.9 | Qwen2.5-VL-32B | Question-state interventions on 100 images and donor vs. outside-quadrant control on 60 |
| C.10 | Qwen2.5-VL-32B | Masking edits on 42 sufficient prefixes and list edits on 100 images with two queries per image |

### Inspect the data

[Original outcomes](../results/appendix/outcomes.json) are grouped first by figure, then by condition. Each pair of strings stores one bit per trial. The same bit position denotes the same image within a comparison, in sorted sample order. List edits store two consecutive queries per image. The order only supports the specified within-figure comparisons. Figure C.3 reads [the Table 1 CSV](../results/table_1/correctness.csv) directly. Use `--input` to analyze another JSON file with the same structure and within-figure pairing.

- **loss** is the reference accuracy minus intervention accuracy, in percentage points. Each condition uses its own unperturbed baseline. A negative value means more correct answers under intervention.
- **accuracy** reports intervention accuracy. **donor-rate** reports matches to the target donor count. For C.6, the reference column gives the no-swap rate. For C.9 the no-patch rate is also in the reference column.
- **donor-shift** and **edited-shift** report the increase in matches to the donor count or edited-list count. The latter averages both queries before sampling images.
- **prefix-share** gives the share of responses in each category. Both columns repeat the observation since there was no intervention.
- **difference** subtracts the two named effects on the same images before bootstrapping. In a `blocked-allowed` row, a positive value indicates a larger loss under Blocked.

Intervals use the 2.5th and 97.5th percentiles of 20,000 bootstrap draws over images. The analysis uses seed 20260923 for B.1–3, C.2, C.4 and C.6, and 20260915 for other rows. It applies this convention to all output rows, including descriptive ones. Some resampled endpoints can differ from the plotted values. The outcome file omits prompts, image identifiers, raw activations and generated text. It supports reanalysis of the saved decisions. It cannot test alternative scoring rules.

## Question-state intervention

For Figure C.9(a), use the [main GPU environment](experiments.md#start-with-one-image)
with Transformers 4.52.3 and the cached Qwen2.5-VL-32B-Instruct checkpoint.
Try a single scene first.

```bash
python scripts/prepare_data.py --output data --sets replay
python experiments/supplementary/question_patching.py data/replay.jsonl --output outputs/patch_one.jsonl --limit 1
python experiments/supplementary/analyze.py --patch-results outputs/patch_one.jsonl
```

Use the complete replay manifest for both the one-image check and the full run.
Omit `--limit` and choose a fresh output path for all 100 images.
The analysis checks that all 12 rows for each item refer to the same image
and target. It requires the registered checkpoint revision on every row.
New files also record the planned image count so that incomplete runs fail
validation even if the last image has all 12 rows. The model is pinned to the Qwen2.5-VL-32B-Instruct revision used in the original experiment. The runner reads the image once per scene. It computes the question twice, with image access allowed and blocked, and appends a filler of the same token length without image access. After replacing question-position K/V, it recomputes the filler before scoring the next digit among 0–6. The filler control only replaces the filler positions. A self-patch must preserve logits exactly.

The runner covers panel (a). Panel (b) uses a distinct donor-scene intervention. The bundled per-image outcomes cover both panels. The CPU tests exercise the mask, cache update order, self-patch validation and readout aggregation. Re-running the model is a separate GPU check.

## Qwen3-VL

[The runner](../experiments/supplementary/qwen3_run.py) uses
[the 32B Instruct checkpoint](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct/tree/0cfaf48183f594c314753d30a4c4974bc75f3ccb)
at revision `0cfaf48183f594c314753d30a4c4974bc75f3ccb`.
It keeps the original images, prompts and scorer, recomputes all baselines
and derives stage positions from the **new** model's generated tokens.

### Check the inputs on CPU

Prepare the synthetic inputs from the repository root. These checks work
in the base environment, without loading Transformers or model weights.
The Qwen3 runner imports the shared study definitions from `experiments/`
and the model code from `src/`. Keep both paths available in its separate environment.

```sh
export PYTHONPATH=src:.
python scripts/prepare_data.py --sets replay followup
python experiments/supplementary/qwen3_run.py --manifest data/replay.jsonl --study stages --check-only
python experiments/supplementary/qwen3_run.py --manifest data/replay.jsonl --study history --history attr --check-only
python experiments/supplementary/qwen3_run.py --manifest data/followup.jsonl --study descriptions --check-only
```

Use one manifest per task, one JSON object per image, with unique
`item_id` values. Image paths are relative to the manifest. The reader
checks the ordered inputs for each built-in study and verifies the image
SHA-256 digests, including donors for stage comparisons.
See [Preparing datasets](datasets.md) for each manifest.

| Paper comparison | Study | Manifest | Conditions |
| --- | --- | --- | --- |
| Fig. B.4, response format | `format` | `fresh.jsonl` or TallyQA | Direct, CoT and immediate answer with full access or knockout from answer onset |
| Fig. B.5, descriptions | `descriptions` | `single.jsonl`, `followup.jsonl` or GQA | None, complete, partial, unrelated. Question-time access is blocked for GQA and allowed for the two counting tasks. |
| Fig. B.6, turn-one history | `history` | `replay.jsonl` | Run separately with `--history label`, `--history attr` and `--history shape`. Each run compares both access conditions and six answer cutoffs. |
| Fig. B.7, attribute expression | `stages` | `replay.jsonl` | Free generation, fixed-prefix replay and stage-specific knockout and donor swaps |

For Fig. B.4, use the [balanced counting set](datasets.md#balanced-counting).
The `direct.jsonl` set has different images. For Direct on TallyQA, the joint
onset knockout masks both the assistant header and decoding rows.

### Run on one GPU

Use a separate Python 3.11 environment for Qwen3. The attention hooks
target Transformers 4.57.6. Keep the environment used for the other
models unchanged. The reference setup used an H100, bf16, SDPA, greedy
decoding and batch size one. Choose a visible GPU with enough memory for
the full model. Prepare inputs before activating this environment.

```sh
python3.11 -m venv "$HOME/.venvs/vlm-qwen3"
. "$HOME/.venvs/vlm-qwen3/bin/activate"
python -m pip install torch==2.14.0 torchvision==0.29.0 transformers==4.57.6 accelerate==1.15.0 pillow==12.3.0
export PYTHONPATH=src:.
python -m unittest discover -s tests -p 'test_qwen3.py'
hf download Qwen/Qwen3-VL-32B-Instruct --revision 0cfaf48183f594c314753d30a4c4974bc75f3ccb
CUDA_VISIBLE_DEVICES=0 python experiments/supplementary/qwen3_run.py \
  --manifest data/replay.jsonl --study history --history label --out outputs/history-label
```

Each invocation requires a new output directory. The model loader reads
the local cache. The runner enables deterministic algorithms and checks
a representative example for unchanged generation under a no-op, forced
replay, mask coverage and image-KV self-swaps before scoring.

The directory contains `run.json` (input digest, study, model revision
and package versions), `checks.json` and one numbered JSONL per image.
Only use files ending with a `completed` record and the corresponding
`result_rows` count. Score each intervention against its own baseline
with identical image, prompt, response format and question access.
Generated text stays in your output directory. For swaps, `donor_answer` and
successfully parsed answers are both strings. A generated EOS at the token
limit counts as a normal ending.

For stage comparisons, use images that reach both stages under the
corresponding question access. The original study included 79 images
with access allowed and 91 with access blocked. The parser marks the
position before the first non-anchor attribute and the position after
sufficient expression. It flags unreachable stages and early endings.
The 16-token replay is exploratory. Many Qwen3 answers ended before the
64-token cutoff. The 64-token analysis in [Table 1](analysis.md#fixed-prefix-replay)
uses Qwen2.5-VL.

### Optional layer and token sweeps

For `--study custom`, add a `cells` array to each manifest row. This
example blocks question rows from layer 4 in one comparison and cuts
off direct image access after 64 output tokens in the other.

```json
[
  {"row_group_layer_starts": {"question": 4, "header": null, "decode": null}},
  {"answer_image_access_cutoff": 64}
]
```

The defaults are CoT, no supplied description, question access allowed
and all 64 layers enabled. The runner adds a matched baseline if missing.
Keep row-group interventions separate from token cutoffs. The reusable
[adapter](../src/vlm_image_dependence/models/qwen3.py) installs attention
hooks for the scoped model instance inside `with engine.interventions():`
and removes them on exit.
