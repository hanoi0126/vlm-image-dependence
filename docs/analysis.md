# Analyzing results

[Experiments](experiments.md) · [Datasets](datasets.md) · **Analysis** · [Supplementary](supplementary.md)

From the repository root, use the [Quick Start](../README.md#quick-start)
environment and activate it with `source .venv/bin/activate`. On CPU,
`make reproduce` draws [Figures 3–6](#main-figures) from the released
estimates, recomputes [Table 1](#fixed-prefix-replay) from paired outcomes
and writes the [appendix results](supplementary.md#appendix-results) to
`outputs/appendix.csv`. The commands below also work individually.

## Main figures

To draw the four PDFs or export one figure as a PNG, run the plotting script.

```sh
python analysis/figures/plot.py --output outputs/figures
python analysis/figures/plot.py --figure 6 --format png --output outputs/figures
```

Each row in [the four CSV files](../results/figures/) is a plotted estimate from
Qwen2.5-VL-32B-Instruct. The plotted unit is percentage points (pp).
The intervals are paired 95% confidence intervals over images. For knockout,
the estimate is accuracy with reference access minus accuracy with knockout,
using a baseline matched to the condition. Negative losses are retained.
`n` is the number of images in the comparison. Where present, `applied`
counts images on which the intervention took effect. The open markers in
Figures 3 and 4 indicate `applied < n`. All images in the comparison count
toward the estimate, including answers ending before the cutoff.

| Figure | Released rows | Comparison |
|---|---:|---|
| 3 | 224 | Synthetic counting and TallyQA. Direct compares question, header and decoding rows separately at 16 layer cutoffs. CoT combines layer and token cutoffs by OR. Synthetic CoT uses the 50-image exploration set. All other panels use 100 images. See Figure C.1 for the separate confirmation experiment. |
| 4 | 60 | Four description conditions and five token cutoffs on 50 images per task. Question access is allowed on synthetic tasks and blocked on GQA. Small horizontal offsets keep overlapping points visible. |
| 5 | 36 | Three histories crossed with two question-access conditions and six token cutoffs, on the same 100 follow-up images. |
| 6 | 6 | Before and after expression, with question access allowed. Knockout uses 85 images reaching both stages. The swap comparison uses a separate common set of 79 images. The right panel shows the change in the rate of answering with each donor's count, relative to no swap. |

### Source records

[provenance.json](../results/figures/provenance.json) records SHA-256 digests
of the source files and exported tables. Redrawing the figures does not require
the source runs. The exported tables preserve the recorded intervals. Two sets
of intervals were computed from per-image paired losses during export (Figure
3b and the left panel of Figure 6). These use 20,000 percentile bootstrap
draws with seed 20260915, keeping the original baseline order in Figure 3b and
sorted image IDs in Figure 6.

[export.py](../analysis/figures/export.py) documents the conversion for anyone
with the original study records. Run it with `--help` for the required paths.
The format directory supplies direct row sweeps and the TallyQA CoT grid.
The layer-64 endpoint comes from the token sweep. The sweeps directory uses
archival file IDs `fig5a`, `fig5b`, `fig6` and `fig7`, mapped to the three
panels of Figure 4 and to Figure 5. The stage cutoffs, knockout predictions
and common-set swap summary feed Figure 6. The raw inputs to this archival
converter are not included in this repository. Rendering verifies saved results
only. Running model inference is a separate step.

## Fixed-prefix replay

Table 1 asks whether earlier image access matters when the visible reasoning is identical.
We tested Qwen2.5-VL-32B-Instruct on 100 synthetic follow-up counting images.
For each image, we recorded the first 64 answer tokens from a run with
question-time image access and a run without it. For each of these two
prefixes we compared four replays.

| Factor | Values |
| --- | --- |
| Prefix source | Image access allowed or blocked while reading the question in the source run |
| Replay access | Image access allowed or blocked while reading the question during replay |
| Answer access | Full, or T64 (block from the prediction of token 65 onward) |

All replays can attend to the image during the first 64 answer tokens. We
force those token IDs and recompute the model states under each replay
condition. Copying the source KV cache would change the experiment.

### Recompute from the bundled outcomes

To print Table 1 on its own, run

```sh
PYTHONPATH=src python analysis/tables/table_1.py
```

This CPU analysis checks the digest of [correctness.csv](../results/table_1/correctness.csv)
and prints the table. To save it as Markdown, add `--output table_1.md`.
The file must be new.

Each CSV row represents one image. Columns follow
`source_{allowed,blocked}__replay_{allowed,blocked}__{full,t64}` with
1 for a strictly correct answer and 0 otherwise. The sample numbers preserve
the source ordering by sorted item ID. The [manifest](../results/table_1/manifest.json)
records the hashes of the three source shards (50, 22 and 28 images)
and the derived CSV. This compact file contains no prompts, images or
generated text. It supports statistical reproduction. Checking the actual
prefix tokens or attention masks requires the raw runs.

### Analyze fresh results

Use one output directory per run. Keep the settings, results and completion
record together. The following command validates them before writing the CSV.

```sh
python analysis/tables/table_1.py --run outputs/replay --write-csv replay.csv
```

The reader checks the model and revision, the study, the number of images
and rows, and the result digest. New runs also include a digest of the settings.
A complete paper run uses 100 images, 800 measurements and a visual budget
of 1,280. An explicit `--limit` is useful for a smoke test. Check the reported
sample size and the input set in `settings.json` before interpreting a result.

For older archives without completion records, pass one or more disjoint
files with `--raw run_a.jsonl run_b.jsonl`. Keep all eight conditions of each
image in the same shard. This mode checks the supplied rows and cannot
establish that an archived job finished. CLI results require `--run`.

Each JSON object contains the following fields.

| Field | Value |
| --- | --- |
| `item_id` | Stable string shared by the eight outcomes |
| `image_sha256` | Lowercase hexadecimal SHA-256 digest of the same image |
| `forced_prefix_source` | `question_allowed` or `question_blocked` |
| `block_question_image_access` | Boolean for the replay |
| `block_answer_image_access` | Boolean, true for T64 |
| `answer_image_access_cutoff` | 64 for T64, absent or null otherwise |
| `generated_token_ids` | List of output token IDs including the forced prefix |
| `strict_correct` | Boolean from the task scorer |

The reader rejects duplicate or incomplete cells, inconsistent images,
and changes to the first 64 tokens within an image and source. It also
checks model and decoding metadata, forced-prefix diagnostics and selected
edge counts when supplied in the original run format. The input must be
scored before aggregation. The script never derives correctness by parsing
text or drops observations based on the answer.

### Estimator

For each image and fixed prefix source, compute the loss as the full-access
correctness indicator minus its T64 counterpart. For the difference row,
subtract the allowed-replay loss from the blocked-replay loss on the same
image. Report the mean times 100 in percentage points. Resample whole images
with replacement (20,000 draws per contrast, NumPy `default_rng` seed
`20260915`) and use the 2.5th and 97.5th percentiles.

In the [paper](https://arxiv.org/abs/2607.12815), the paired differences are
8 pp [1, 15] for prefixes from the allowed condition and 20 pp [9, 31] for
prefixes from the blocked condition. The [regression test](../tests/test_replay.py)
checks all eight accuracies and the six reported intervals.

## Compare new runs

For the [main experiments](experiments.md#choose-a-study) other than `replay`,
pass one completed output directory to [compare.py](../analysis/compare.py).
For example, after running the follow-up description study, use

```sh
python analysis/compare.py outputs/followup > outputs/followup.csv
```

The script reports paired effects and 95% bootstrap intervals. Accuracy loss
is reference accuracy minus intervention accuracy in percentage points.
Swap target rows also report how much more often the model answers with the
donor's count. Each contrast uses 20,000 image-level draws.

Synthetic CoT uses manifest order and seed 20260915. The other studies sort
image IDs and use seed 20260923, except for stage knockout, which uses
20260915. Reordering inputs or changing model outputs can affect the intervals.
The [figure scripts](#main-figures) use the archived intervals.
