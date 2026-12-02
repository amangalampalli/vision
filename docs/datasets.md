# Datasets and provenance

[Documentation index](README.md) · [Project overview](../README.md)

All commands run from the repository root.

Preparation writes the local collection to `artifacts/datasets/vision50/`:

- `manifest.json`: 50 task records with original image paths, answer-free search
  queries, tight target boxes, source revisions, source URLs, and checksums.
- `cases.csv`: a compact task list, including V*Bench questions and reference answers.
- `audit.json`: counts, native resolutions, target sizes, and integrity checks.
- `images/` and `annotations/`: original image bytes and original annotations.
- `vstar.json` and `dota.json`: source-specific selection rules and provenance.

```bash
# Reproduce both selections; verified local caches avoid repeat downloads.
uv run python -m vision.datasets
# Recheck every asset and rebuild the combined task list without downloading.
uv run python -m vision.datasets --audit-only
```

The V*Bench selection uses the official `craigwu/vstar_bench` repository's
single-target attribute questions: 25 distinct annotated target labels, a seeded
selection, longest edge at least 2000 pixels, and target area at most 1%.
Original questions/options/answers are retained separately from object-search
queries. A single target annotation does not establish that no visually similar
object occurs elsewhere. These images are natively about 2–3K; they are not upscaled
or described as 4K. The current engine localizes objects; it does not yet score
answers to those attribute questions.

The DOTA selection uses 25 native validation PNGs from a pinned mirror of DOTA 1.0,
each at least 4096 pixels on its longest edge. Every chosen class occurs exactly
once in the original image annotations, is not marked difficult, and occupies
at most 1% of the image. The original oriented polygon is preserved alongside its
axis-aligned enclosing box. Queries use only annotated object classes, such as
“the small vehicle” or “the storage tank”; no colors, serial numbers, or OCR labels
are invented. The sampler chooses the smallest qualifying unique class in each
image. Ten classes appear across 25 distinct scenes.

This is a curated demonstration/evaluation subset, not an official benchmark
score. Use strict localization IoU ≥ 0.5 and assess VQA answers separately; model
confidence alone is not measured accuracy. No Ember calls were made while
preparing the dataset. The mock is a magenta detector and will not recognize
these real-world targets. To run one with a configured Ember API key:

```bash
uv run python run_demo.py --image artifacts/datasets/vision50/images/dota/P2645.png --query "the small vehicle" --budget 15
```

Original images total about 657 MB. The DOTA gzip archive requires a sequential
scan (~3.28 GB transfer for this selection), but only selected PNGs are retained.
The viewer accepts 80 MiB uploads to accommodate the largest selected native PNG.
Dataset files are ignored by Git and are not bundled into the Python wheel.

Sources: [official V* project and annotation schema](https://github.com/penghao-wu/vstar),
[official V*Bench files](https://huggingface.co/datasets/craigwu/vstar_bench),
[official DOTA terms and annotation schema](https://captain-whu.github.io/DOTA/dataset),
and [the pinned-data mirror](https://huggingface.co/datasets/isaaccorley/dota).
DOTA permits academic use only and prohibits commercial use. The V* code's MIT
license does not replace source-image terms; retain the original provenance and
applicable image rights when using or sharing the collection.

See [calibration](calibration.md) for the separate training-image collection and
[benchmarking](benchmarking.md) for evaluating the full subset before choosing demos.
