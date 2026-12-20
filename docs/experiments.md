# Running experiments

**Experiments** · [Datasets](datasets.md) · [Analysis](analysis.md) · [Supplementary](supplementary.md)

Start here to generate new predictions. For the released results, see
[Figures 3–6 and Table 1](analysis.md) or [Appendices B and C](supplementary.md).
The [Qwen3-VL runs](supplementary.md#qwen3-vl) use a separate environment.

## Start with one image

Run from the repository root on a CUDA machine. The main experiments use eager attention, bfloat16 and a single GPU. Choose a device with room for the checkpoint, activations and KV cache. The 32B replay was tested on an H100 NVL. The command below uses GPU 0.

```sh
uv sync --locked --python 3.12 --extra data --extra inference
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0

hf download Qwen/Qwen2.5-VL-32B-Instruct --revision 7cfb30d71a1f4f49a57592323337a4a4727301da
python scripts/prepare_data.py --sets replay followup
python experiments/question_access/run.py --study replay --manifest data/replay.jsonl --limit 1 --output outputs/replay-one
python analysis/tables/table_1.py --run outputs/replay-one
```

The runner loads the cached checkpoint offline. Use `--check-only` to check
image hashes and count the planned measurements on CPU. This creates no output
directory and does not require model weights.

For [Table 1](analysis.md#fixed-prefix-replay), remove `--limit 1` and choose
a new output directory. Verify that the run finished with 100 images and
800 measurements before aggregating the results.

## Choose a study

Prepare the [dataset](datasets.md) first. Run `experiments/<folder>/run.py`
with one `--study` and one `--manifest data/<stem>.jsonl`. The counts below
apply to Qwen2.5-VL-32B-Instruct, the default model.

| Study definitions | `--study` | Manifest stem | Measurements per eligible image |
| --- | --- | --- | ---: |
| [`response_format`](../experiments/response_format/studies.py) | `direct` | direct or tallyqa | 49 |
| [`response_format`](../experiments/response_format/studies.py) | `cot` | single or tallyqa | 65 |
| [`response_format`](../experiments/response_format/studies.py) | `format` | fresh or tallyqa | 6 |
| [`description_type`](../experiments/description_type/studies.py) | `descriptions` | single, followup or gqa | 24 |
| [`question_access`](../experiments/question_access/studies.py) | `history` | replay | 42 |
| [`question_access`](../experiments/question_access/studies.py) | `replay` | replay | 8 |
| [`attribute_expression`](../experiments/attribute_expression/studies.py) | `stages` | replay, 85 paired images | 3 |
| [`attribute_expression`](../experiments/attribute_expression/studies.py) | `swap` | replay, 79 paired images | 10 |

Each folder defines its comparisons and input sets in `studies.py`.
Its `run.py` passes those studies to the [shared CLI](../experiments/cli.py).
The [registry](../experiments/registry.py) combines the four groups for
validation and analysis. The [runner](../src/vlm_image_dependence/generation/runner.py)
executes the planned interventions.

Use the complete manifest even with `--limit`. The runner identifies each
ordered input set by its content, including image hashes, prompts, answers
and frozen prefixes. Local image paths may change. For example, `format`
accepts `fresh` and TallyQA and rejects the 100-image `direct` set.
The main runner also accepts `--allow-custom` for exploratory inputs.
It records out-of-design inputs as `custom`. Use the default visual budget
and the listed input set for paper comparisons.

For example, compare description conditions on the 50 follow-up images.

```sh
python experiments/description_type/run.py --study descriptions --manifest data/followup.jsonl --check-only
python experiments/description_type/run.py --study descriptions --manifest data/followup.jsonl --output outputs/followup
python analysis/compare.py outputs/followup > outputs/followup.csv
```

Use [the replay reader](analysis.md#analyze-fresh-results) for `replay`.
For the other seven studies, [compare.py](analysis.md#compare-new-runs)
reads a completed output directory.

## Interpreting a run

- `settings.json` records the input set, checkpoint revision, visual budget, manifest digest and package versions. `results.jsonl` holds the generated tokens, scores, selected attention edges and intervention settings. `complete.json` records the final row count and the SHA-256 digests of the settings and results. A failed run can leave partial output. Use a new directory for each attempt.
- The knockout targets attention edges to image-token columns. The assistant header includes any prompt-supplied `Answer:` marker. A cutoff of 0 starts at that header. A positive cutoff `k` preserves the first `k` output tokens, including teacher-forced tokens. A separate layer cutoff can block earlier access in a suffix of layers. Single-turn prompts retain the newline after the image. Information already carried by text states can remain available.
- An answer ending before a temporal cutoff stays in the analysis. `answer_intervention_applied` distinguishes reaching the mask from requesting it. The runner checks the observed edge counts for question, header and decoding rows and verifies available full-access baselines against a native forward on the first example.
- `planned_blocked_layer_count` counts layers targeted by the mask. `blocked_layer_count` counts distinct layers where at least one edge was actually selected, across the question, header and decoding phases. A response can end before the first masked prediction. In that case a time-only mask has a positive planned count and an observed count of zero.
- Batched Qwen comparisons run four rows at a time and discard duplicated padding rows. The Direct layer sweep, swaps and InternVL use individual forwards. Compare within a study on a matching execution schedule. For the expression experiment, a changed free-generation prefix stops the run because the frozen stage positions would no longer align.
- The [model registry](../src/vlm_image_dependence/models/registry.py) also lists `--model 3b`, `7b` and `internvl3-14b`. Cache the listed revision before use. InternVL uses the checkpoint's custom code through `trust_remote_code=True`. Review that code before loading. Frozen replay, stages and swap are specific to the 32B Qwen2.5 model.
