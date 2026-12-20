# Preparing datasets

[Experiments](experiments.md) · **Datasets** · [Analysis](analysis.md) · [Supplementary](supplementary.md)

Run the commands from the repository root. For CPU preparation, install the
`data` extra for the Parquet files and Hugging Face downloads. If you already
have the [inference environment](experiments.md#start-with-one-image), use
that environment and skip this setup.

```sh
uv sync --locked --extra data
source .venv/bin/activate
```

## Choose a manifest

| Manifest under `data/` | Images | Paper comparison | Source |
| --- | ---: | --- | --- |
| `direct.jsonl` | 100 | Fig. 3, Direct layer sweep | [Training split](#single-turn-counting) |
| `single.jsonl` | 50 | Fig. 3, CoT sweep and Fig. 4(a), descriptions | [Validation split](#single-turn-counting) |
| `fresh.jsonl` | 100 | Figs. B.4 and C.1, response format | [Independent balanced set](#balanced-counting) |
| `followup.jsonl` | 50 | Fig. 4(b), descriptions | [Follow-up scenes](#follow-up-counting) |
| `replay.jsonl` | 100 | Figs. 5 and 6, Table 1 | [Follow-up scenes and donors](#follow-up-counting) |
| `tallyqa.jsonl` | 100 | Fig. 3 and format controls | [TallyQA](#tallyqa-simple-counting) |
| `gqa.jsonl` | 50 | Fig. 4(c), descriptions | [GQA](#gqa-relation-color) |

Image paths resolve relative to the manifest. The single-turn counting sets
use a budget of 256 visual tokens. Follow-up counting, TallyQA and GQA use
1,280. The preparation scripts verify the images against reference hashes.

## Single-turn counting

```sh
python scripts/prepare_data.py --sets direct single
```

The script selects `color_count` from the pinned
[readout-diagnostics dataset](https://huggingface.co/datasets/Hanoi0126/readout-diagnostics/tree/2a34ff28e2d815fafafc98e6faffbd13392cd7c0/data).
To read both Parquet files locally, add `--readout PATH` with the directory
containing the `train` and `val` files.

## Follow-up counting

```sh
python scripts/prepare_data.py --sets replay followup
```

The `replay` set contains three recolored donor variants per image.
The [input records](../assets/inputs/replay.jsonl) include paired 64-token
prefixes and cutoffs for attribute expression. The `followup` set uses separate
scenes for the description comparison. The first user message contains the
question followed by the additional information, matching the executed runs.

## Balanced counting

Use this set for the count-balanced confirmation panels in Figures C.1 and B.4.
Figure 3 uses the separate `direct` and `single` samples.

```sh
python scripts/prepare_fresh.py --output data
```

This CPU-only script needs Pillow and the Python standard library. It generates
100 original PNGs under `data/fresh/` and an ordered manifest at
`data/fresh.jsonl`. Paths in the manifest are relative to its parent directory.
Reusing the same output location checks the bytes of existing files and leaves
them unchanged. Conflicting files cause an error.

### Selection and verification

The generation seed is 20260925. Scene indices 0 through 99 cycle through
target counts 1 through 5, yielding 20 images per count. Each 256 × 256 image
contains six or seven shapes. The generator retries placement
with a separate seed per scene and attempt. The five shuffled answer options map the target count to a letter.

The submitted manuscript lists radii of 18, 24, 30 and 36 pixels for
single-turn images. These values apply to the exploration and Direct samples.
The independently generated balanced set uses 18, 25, 31 and 37 pixels,
as verified against the original images.

The reference digest in the script covers all 100 ordered input records,
including each PNG's SHA-256 digest, the exact question, the A–E options and
the answer key. It excludes local paths and unused metadata. The generator
checks that digest before writing. Use the pinned Pillow version when comparing
PNG bytes across environments.

For each image, the format control crosses Direct, CoT and the immediate-answer
control (CoT prompt followed by a forced `Answer:` prefix) with full access or
answer-side knockout from onset. Question-time image access remains allowed.
The visual token budget is 256. No attribute descriptions are supplied in these
600 conditions per model.

## Real images

The two [selection indexes](../assets/real/) identify the exact images and
questions used in the TallyQA and GQA panels of Figures 3 and 4. They contain
identifiers, checksums, and, for GQA, the character length of a neutral control.
They contain no images, benchmark questions, answers, or scene graphs. The
preparation script uses local files, does not download anything, and requires
no model weights or GPU. Keep the generated JSONL files with your local data.

### TallyQA simple counting

Use the TallyQA test annotations as a JSON list and the original Visual Genome
JPEGs from the GQA image distribution. The JPEG directory should contain files
named `<image_id>.jpg`. TallyQA and GQA use the same image directory.

```sh
python scripts/prepare_real.py --dataset tallyqa \
  --images data/gqa/images --questions data/tallyqa/test.json \
  --output data/tallyqa.jsonl
```

The 100 simple counting questions cover unique images. Each answer from 1 to
4 appears 25 times. The model is asked for a nonnegative integer. The numeric
keys 0–9 serve the scorer and are not shown as options. The order follows the
original interleaved selection.

### GQA relation-color

Use GQA validation scene graphs (`val_sceneGraphs.json`) and the validation
shards in the [vikhyatk/gqa snapshot](https://huggingface.co/datasets/vikhyatk/gqa/tree/df49aea15eba65fd3313d8b037e1ee6a4decf8a7/data).
This step needs `pyarrow`. Set `--questions` to the directory holding the
`val_balanced*.parquet` files. The script reads the image filename and the
question lists from those shards, and reads the actual image bytes from
`--images`.

```sh
python scripts/prepare_real.py --dataset gqa \
  --images data/gqa/images --questions data/gqa/questions \
  --graphs data/gqa/val_sceneGraphs.json --output data/gqa.jsonl
```

Figure 4(c) used the first 50 unique images after seeded ordering of
eligible GQA validation questions (ranks 1–50). Table A.3 of the submitted
manuscript lists ranks 51–100. The index here follows the executed runs.
Each question index is zero-based within the corresponding image's question
list. The original seeded option order, scene descriptions, color filtering,
and length-matched neutral text are reconstructed locally. `neutral_chars`
preserves the exact text of the original token-matched control without
requiring its tokenizer. The task uses five answer options derived for this
experiment. This selection does not include the separate confirmation sample
or the additional tasks in the appendix.

### Verification and paths

Both commands set the first turn to the fixed image prompt and `Ready.`
reply from the paper. Each original JPEG must match its SHA-256 digest. A
second digest checks the ordered inputs (questions, choices, gold keys,
histories, descriptions and image hashes) before writing. The generated
`image_path` values are relative to the JSONL file. If you move the images,
regenerate the manifest in the desired directory. Existing files are never
overwritten.
