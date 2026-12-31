# 📸 AI Photo Curator

[![CI](https://github.com/bhargavkukadiya/ai-photo-curator/actions/workflows/ci.yml/badge.svg)](https://github.com/bhargavkukadiya/ai-photo-curator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-regression%20suite-brightgreen.svg)](tests/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14+-ee4c2c.svg)](https://pytorch.org/)
![Hardware](https://img.shields.io/badge/hardware-Apple%20Silicon%20(MPS)%20%7C%20CUDA%20%7C%20CPU-orange.svg)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)

> **Production-grade, AI-powered photo curator that automatically ranks, deduplicates, and curates the best photos from large collections for your albums with staged writes and recoverable rollback.**

---

## 📑 Table of Contents

- [✨ Features](#features)
- [🧠 How It Works](#how-it-works)
- [⚡ Performance & Benchmarks](#performance--benchmarks)
- [📦 Installation](#installation)
- [🚀 Quick Start](#quick-start)
- [⚙️ Advanced Usage](#advanced-usage)
- [🛠️ CLI Reference](#cli-reference)
- [📊 Preview CSV Schema](#preview-csv-schema)
- [🖼️ Supported Formats](#supported-formats)
- [🛡️ Transactional Safety & Security](#transactional-safety--security)
- [🧪 Testing & Development](#testing--development)
- [🤝 Community & Contributing](#community--contributing)
- [📄 License & Acknowledgements](#license--acknowledgements)

---

<a id="features"></a>

## ✨ Features

- 🎯 **Multi-Signal AI Quality Engine**:
  - **Technical Quality (40%)**: Laplacian variance for edge sharpness, measured at one common size, plus normalized luminance exposure.
  - **Aesthetic Quality (40%)**: Batched OpenAI CLIP (`ViT-B/32`) cosine similarity scored against a configurable semantic reference prompt (`--ref_text`).
  - **Facial Emotion Detection (20%, optional)**: DeepFace facial analysis to prioritize genuine smiles and joy in group and portrait photos.
- ⚡ **Vectorized Burst-Shot Deduplication**: Selected embeddings are kept unit-normalized in one preallocated matrix, so each candidate costs a single matrix-vector product when suppressing redundant burst shots by cosine similarity (`--dedup_threshold`).
- 🛡️ **Two-Phase Transactional Commit**:
  - Isolated temporary staging (`.curator_stage_*`) with automatic rollback on errors.
  - Non-destructive JSON manifest tracking (`.curator_manifest.json`) and untracked-file protection.
  - Exclusive-create fallback (`O_CREAT | O_EXCL` reservation, then rename) for filesystems without hard links such as exFAT and FAT32, without copying any photo twice.
- 💾 **Memory-Efficient Batch Ingestion**: Downsamples photos after decode to a 1024px maximum edge. The retained PIL RGB and OpenCV BGR pixel buffers use at most ~6.29 MB per image (~201 MB for a batch of 32), excluding model memory and temporary allocations.
- 🚀 **Hardware Accelerated**: Explicit device selection for Apple Silicon (`mps`), NVIDIA GPUs (`cuda`), and multi-core `cpu`.
- 📊 **Actionable Dry-Run & CSV Previews**: Use `--dryrun` to export rankings with explicit status annotations (`Selected`, `Duplicate_Suppressed`, `Rank_Cutoff`) before copying. Normal runs export the CSV after the album commit.
- 🧪 **Comprehensive In-Memory Test Suite**: Unit and security regression tests with mocked neural inference, plus optional backend smoke checks.

---

The default weights are 40% technical, 40% aesthetic, and 20% emotion when the emotion backend initializes successfully. Otherwise, the two active default weights become 50% each.

<a id="how-it-works"></a>

## 🧠 How It Works

```mermaid
flowchart TD
    %% Ingestion Stage
    RAW["📸 Raw Photo Collection<br/>JPG, PNG, WebP, HEIC"] --> DISCOVERY["Recursive Discovery<br/>Exclude Output & Earlier Nested Albums"]
    DISCOVERY -- "Album locked or unusable" --> REJECT
    DISCOVERY --> RESIZE["Decode & Orient<br/>Then Downscale to 1024px Max Edge"]

    %% Scoring Stage
    RESIZE --> TECH["Technical Quality<br/>Laplacian Sharpness & Exposure"]
    RESIZE --> AES["Aesthetic Quality<br/>Batched CLIP ViT-B/32"]
    RESIZE --> EMO["Facial Emotion<br/>Optional DeepFace Happiness"]

    TECH --> FUSION["Dynamic Score Fusion<br/>Normalized Weights (0.0 - 1.0)"]
    AES --> FUSION
    EMO --> FUSION

    %% Selection Stage
    FUSION --> RANK["Score Ranking<br/>Sorted Descending by Total"]
    RANK --> DEDUP["Optional Deduplication<br/>Vectorized Cosine Comparison"]
    DEDUP --> CHECK{"Cosine Similarity<br/>&ge; Threshold?"}

    CHECK -- "Yes (Near-Duplicate)" --> SUPPRESS["Duplicate Suppressed<br/>Flagged in CSV Preview"]
    CHECK -- "No (Distinct Photo)" --> SELECT["Candidate Selected<br/>Top Ranked within Target"]

    %% Storage Stage
    SELECT --> DRYRUN{"Dry run?"}
    DRYRUN -- "Yes" --> CSV
    DRYRUN -- "No" --> LOCK["Exclusive Album Lock<br/>Atomic .*.curator.lock"]
    LOCK -- "Contended" --> REJECT["Reject Overlapping Writer<br/>Checked Before Scoring & Copying"]
    LOCK -- "Acquired" --> STAGE["Two-Phase Staging<br/>Isolate in .curator_stage_*/"]
    STAGE --> BACKUP["Backup Previous Album<br/>Tracked Photos & Both Manifests"]
    BACKUP --> COMMIT["Publish Each Photo<br/>Hard Link / Exclusive Reserve & Rename"]

    COMMIT --> MANIFEST["Publish New Manifest<br/>No-Clobber Creation"]
    BACKUP -. "On Error / Ctrl-C / SIGTERM" .-> ROLLBACK["Attempt Rollback<br/>Retain Backups if Recovery Is Incomplete"]
    COMMIT -. "On Error / Ctrl-C" .-> ROLLBACK
    MANIFEST -. "On Error / Ctrl-C" .-> ROLLBACK

    MANIFEST --> UNLOCK["Release Album Lock"]
    UNLOCK --> CSV{"Preview CSV requested?"}
    CSV -- "Yes" --> REPORT["Stage & Publish CSV<br/>Overwrite and Source-Alias Checks"]
    CSV -- "No" --> OUT["🎉 Curated Selection<br/>Album Copies Unless Dry Run"]
    REPORT --> OUT

    %% Modern Theme Styling
    classDef default fill:#161b22,stroke:#30363d,stroke-width:1.5px,color:#e6edf3;
    classDef source fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef scoring fill:#241d3d,stroke:#a78bfa,stroke-width:1.5px,color:#f5f3ff;
    classDef decision fill:#312006,stroke:#fbbf24,stroke-width:2px,color:#fffbeb;
    classDef success fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#ecfdf5;
    classDef failure fill:#450a0a,stroke:#f87171,stroke-width:1.5px,color:#fef2f2;

    class RAW source;
    class TECH,AES,EMO,FUSION scoring;
    class CHECK,LOCK,DRYRUN,CSV decision;
    class SELECT,MANIFEST,UNLOCK,REPORT,OUT success;
    class SUPPRESS,REJECT,ROLLBACK failure;
```

---

<a id="performance--benchmarks"></a>

## ⚡ Performance & Benchmarks

The first five measurements were recorded for the original v1.0.0 release; they are historical examples, not benchmarks rerun against the current dependency lock. The final row measures the v2.0.0 deduplication implementation. Runtime and peak memory depend on hardware, image format, aspect ratio, and installed backends.

| Operation / Metric | Previous Baseline | Optimized | Notes |
|---|---|---|---|
| **Burst Deduplication (5,000 photos)** | `4.245s` (Scalar loop) | **`0.114s`** (Vectorized) | **37× faster** batch matrix similarity |
| **Retained Buffers per 48MP Photo (8000×6000)** | ~288 MB retained (Dual PIL RGB + OpenCV BGR) | **~4.72 MB** retained (Dual 1024px buffers) | **>98% retained buffer reduction** |
| **Retained Batch Memory (32 Photos in RAM)** | ~9.2 GB uncompressed | **~151 MB** downscaled | Prevents cumulative batch accumulation |
| **Transient Decode Peak (Single 48MP JPEG)** | ~569 MiB peak RSS | ~569 MiB peak RSS | Full-resolution initial decode & EXIF transpose |
| **Original Release Test Suite (95 tests)** | N/A | **~2.4s** | Fast isolated mock & unit tests |
| **Distinct-Photo Deduplication (5,000 selected, 512-d)** | `3.7s` (re-stacked selections) | **`~0.2s`** (preallocated unit matrix) | v2.0.0; 0.15–0.20s over repeated Apple Silicon CPU runs, `--target 5000` |

> [!NOTE]
> The ~4.72 MB buffer example is for an 8000×6000 image resized to 1024×768. A square image can retain two 1024×1024 RGB/BGR buffers (~6.29 MB combined, or ~201 MB for 32 photos). These figures cover pixel buffers only. Full-resolution decoding, EXIF transposition, high-bit-depth conversion, model weights, and inference need additional memory. Pillow refuses to decode images above ~179 megapixels (twice its default `MAX_IMAGE_PIXELS` of ~89.5 MP); images between ~89.5 MP and ~179 MP only trigger a warning and are decoded at full resolution before downsampling.

---

<a id="installation"></a>

## 📦 Installation

### Option 1: Install from Source (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/bhargavkukadiya/ai-photo-curator.git
cd ai-photo-curator

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install core dependencies
pip install -e .
```

PyTorch 2.14+ publishes wheels for macOS 14 or later on Apple Silicon, Linux (x86_64 and ARM64), and Windows x86_64. Intel Macs, older macOS versions, and Windows on ARM cannot install the current dependencies.

Python 3.11 or later is required. Older Python dependency branches have been removed so installations can use patched image decoders and ML backends.

After installation, the `ai-photo-curator` CLI command and the backwards-compatible `photo-curator` alias are available while that environment is active. You can also run `python -m photo_curator` or the legacy `python album_selector.py` from the checkout.

### Option 2: Install with Optional Extras

```bash
# Optional: Facial emotion scoring (DeepFace)
pip install -e ".[emotion]"

# Optional: Apple/Android HEIC & HEIF photo support
pip install -e ".[heic]"

# Install everything (Core + Emotion + HEIC + Test Suite)
pip install -e ".[all,dev]"
```

> [!NOTE]
> On the first run, the CLIP model (`clip-ViT-B-32`, ~605 MB of weights) downloads automatically into the Hugging Face cache (normally `~/.cache/huggingface/`).

DeepFace initializes only when emotion scoring is enabled. Expected backend initialization failures disable emotion scoring and rebalance the remaining weights. Real facial analysis may download additional DeepFace model weights on first use.

DeepFace 0.0.102+ runs on TensorFlow, PyTorch, or ONNX Runtime and, unless told otherwise, picks the first one installed in that order. The `emotion` extra installs TensorFlow (through `keras` and `tf-keras`; roughly 230–610 MiB depending on the platform), so emotion scoring runs on TensorFlow. To use another installed backend, set `DEEPFACE_BACKEND_ENGINE` to `pytorch` (PyTorch is a core dependency) or `onnx` (ONNX Runtime comes with DeepFace). The test suite covers only the default backend, and an unrecognized value disables emotion scoring.

### Option 3: Reproduce the Dependency Lock

```bash
python -m pip install --upgrade uv
uv sync --frozen
uv run --frozen ai-photo-curator --help
```

For optional backends, add `--extra emotion --extra heic` to both `uv sync` and `uv run`. A pip installation uses the version constraints in `pyproject.toml`; the frozen uv commands use the exact versions in `uv.lock`, which supports Python 3.11.5 and later. On Linux, the locked PyTorch 2.16.0 build uses CUDA 13.2, so `--device cuda` may need a newer NVIDIA driver than 2.0.0 did.

<a id="upgrading-an-existing-environment"></a>

### Upgrading an Existing Environment

**From 2.0.x**, update the checkout and repeat the install command you normally use; no migration is needed. Technical scores change for photos smaller than 1024px, so export new reports before comparing results.

**From versions before 2.0.0**, follow the steps below. Photo Curator depends on a single OpenCV package, `opencv-contrib-python-headless`, the build that DeepFace 0.0.102+ and retina-face 0.0.19+ also require. Versions before 2.0.0 depended on `opencv-python`. Both packages install the same `cv2` files, so while both are present, removing either one can break `import cv2` and with it core scoring.

With uv, sync with the `--extra` flags you normally use and reinstall the headless package in the same step:

```bash
uv sync --frozen --reinstall-package opencv-contrib-python-headless   # e.g. add: --extra dev --extra emotion
```

A plain `uv sync` removes `opencv-python`, but if both OpenCV packages were already installed it keeps the existing headless package (its version already matches the lock) without restoring the `cv2` files the removal deleted. The reinstall restores them and is harmless otherwise; it is also the repair if a plain sync already left `import cv2` broken. Alternatively, delete `.venv` and run `uv sync --frozen` again with your extras.

pip never removes packages that are no longer required, so migrate a pip environment in this order:

```bash
# 1. Reinstall with the extras you use. If DeepFace is installed, include the
#    emotion (or all) extra: this upgrades DeepFace to 0.0.102+ and retina-face
#    to 0.0.19+, which no longer depend on opencv-python.
pip install -e ".[emotion]"    # or: pip install -e .   /   pip install -e ".[all,dev]"

# 2. Remove the old OpenCV package.
pip uninstall -y opencv-python

# 3. Restore the shared cv2 files without reinstalling or upgrading anything else.
pip install --force-reinstall --no-deps opencv-contrib-python-headless

# 4. Confirm that nothing is missing and cv2 imports. `pip list` should show
#    opencv-contrib-python-headless and no other opencv-* package.
pip check
python -c "import cv2; print(cv2.__version__)"
```

Upgrade DeepFace before removing `opencv-python`. DeepFace 0.0.101 and earlier still require `opencv-python`, so leaving them in place makes `pip check` fail, and the next install puts `opencv-python` back.

---

<a id="quick-start"></a>

## 🚀 Quick Start

### 1. Basic Curation

Select the top 50 photos from a collection and copy them to `./selected` with zero-padded index prefixes:

```bash
ai-photo-curator --input ./my_photos --output ./selected --target 50
```

### 2. Dry Run with Burst Deduplication & CSV Preview

Score all readable photos, suppress near-duplicates with similarity $\ge 0.90$ until the selection target is reached, and export rankings without copying:

```bash
ai-photo-curator \
  --input ./sample_photos \
  --output ./album \
  --target 5 \
  --dedup_threshold 0.90 \
  --no_deepface \
  --preview_csv preview_scores.csv \
  --dryrun
```

Sample scores from [sample_scores.csv](sample_scores.csv), with selection statuses illustrating the five-photo target above. The scores were recorded with version 2.1.0 and its locked dependencies on Apple Silicon. Scores can vary with the model, dependency versions, and hardware; the checked-in CSV contains component scores without a `Status` column.

| Photo | Total Score | Technical | Aesthetic | Emotion | Status |
|---|---|---|---|---|---|
| `river.jpg` | **0.6832** | 0.9775 | 0.3889 | 0.0000 | `Selected` |
| `fjord.jpg` | **0.6786** | 0.9835 | 0.3737 | 0.0000 | `Selected` |
| `mountain.jpg` | **0.6374** | 0.9362 | 0.3387 | 0.0000 | `Selected` |
| `forest.jpg` | **0.5716** | 0.7656 | 0.3775 | 0.0000 | `Selected` |
| `waterfall.jpg` | **0.5384** | 0.7003 | 0.3765 | 0.0000 | `Selected` |
| `castle.jpg` | **0.5073** | 0.6795 | 0.3351 | 0.0000 | `Rank_Cutoff` |
| `flower.jpg` | **0.4944** | 0.6220 | 0.3668 | 0.0000 | `Rank_Cutoff` |
| `vulture.jpg` | **0.4272** | 0.5235 | 0.3308 | 0.0000 | `Rank_Cutoff` |
| `portrait.jpg` | **0.4035** | 0.4616 | 0.3455 | 0.0000 | `Rank_Cutoff` |
| `jellyfish.jpg` | **0.3602** | 0.3102 | 0.4102 | 0.0000 | `Rank_Cutoff` |

---

<a id="advanced-usage"></a>

## ⚙️ Advanced Usage

### Custom Scoring Weights

Customize curation for landscape and architectural photography (e.g. 50% sharpness, 50% aesthetics, zero emotion):

```bash
ai-photo-curator \
  --input ./nature_trip \
  --output ./album \
  --no_deepface \
  --weight_technical 0.5 \
  --weight_aesthetic 0.5
```

> [!TIP]
> When `--no_deepface` is passed or DeepFace is missing or cannot be initialized, the remaining weights are renormalized to sum to 1, so the composite score stays within `[0.0, 1.0]` without a disabled signal dragging it down. While emotion scoring is active, a photo without a detected face, or whose analysis fails, scores 0 for emotion and keeps that weight.

### Hardware Acceleration

```bash
# Apple Silicon with MPS support
ai-photo-curator --input ./photos --output ./album --device mps --batch_size 32

# NVIDIA CUDA
ai-photo-curator --input ./photos --output ./album --device cuda --batch_size 64

# Multi-Core CPU
ai-photo-curator --input ./photos --output ./album --device cpu --batch_size 16
```

### Custom Aesthetic Prompts

Tailor aesthetic scoring for specific album themes:

```bash
# Family portraits
ai-photo-curator --input ./family --output ./album --ref_text "a warm happy family portrait with natural lighting"

# Architectural photography
ai-photo-curator --input ./travel --output ./album --ref_text "stunning architecture sharp symmetrical award-winning photograph"
```

---

<a id="cli-reference"></a>

## 🛠️ CLI Reference

| Flag | Type | Default | Description |
|---|:---:|:---:|---|
| `--input` | `Path` | *required* | Directory containing photos (scanned recursively). |
| `--output` | `Path` | *required* | Destination directory for selected photos. |
| `--target` | `int` | `200` | Maximum number of photos to select; fewer may remain after decoding or deduplication. |
| `--batch_size` | `int` | `32` | Batch size for neural CLIP inference. |
| `--device` | `str` | `cpu` | PyTorch execution device (`cpu`, `cuda`, or `mps`). |
| `--preview_csv` | `Path` | `None` | Export full rankings and selection status to CSV. |
| `--ref_text` | `str` | `"a beautiful photograph"` | Reference semantic prompt for aesthetic scoring. |
| `--weight_technical` | `float` | `0.4` | Weight for technical quality (sharpness + exposure). |
| `--weight_aesthetic` | `float` | `0.4` | Weight for CLIP aesthetic quality. |
| `--weight_emotion` | `float` | `0.2` | Weight for facial emotion happiness score. `0` skips loading and running DeepFace. |
| `--dedup_threshold` | `float` | `None` | Cosine similarity threshold `[0.0-1.0]` for duplicate suppression (e.g. `0.90`). |
| `--no_deepface` | `flag` | `false` | Disable facial emotion detection. |
| `--overwrite` | `flag` | `false` | Reuse a nonempty album, replace manifest-tracked photos, and permit replacement of an existing preview CSV. Untracked photo collisions are rejected. |
| `--dryrun` | `flag` | `false` | Score and rank without copying photos; a requested preview CSV is still written. |

`--target` and `--batch_size` must be positive integers. Weights must be finite and non-negative, with at least one positive active weight. `--dedup_threshold` must be finite and within `[0.0, 1.0]`; `1.0` also suppresses identical embeddings despite cosine roundoff. The requested device must be available.

The output cannot equal or contain the input directory, however its name is spelled on a case-insensitive filesystem. An output nested inside the input is allowed and excluded from discovery. Earlier albums nested inside the input (directories holding `.curator_manifest.json` or `.curator_manifest.txt`) are also skipped, so their copies do not compete with the originals; an input that is itself an album is still scanned. macOS `._*` sidecar files are ignored, and folders that cannot be read are skipped with a warning. An existing nonempty output requires `--overwrite` for a copy run; files the operating system adds by itself, such as `.DS_Store`, do not count. A locked, unwritable, or invalid album is reported before scoring starts. Preview destinations must not be directories, the output path itself, symlinks, source-photo aliases, manifest or album lock names, or supported image filenames. Reports are exported after the copy step, so an export failure does not undo a successfully copied album. If copying fails, the report is still written so the scores are not lost, `Selected` then means chosen rather than copied, and the command exits with status 1.

---

<a id="preview-csv-schema"></a>

## 📊 Preview CSV Schema

When `--preview_csv <filename>.csv` is passed, Photo Curator writes a structured report with the following columns:

| Column | Type | Example | Description |
|---|:---:|:---:|---|
| `Path` | `str` | `photos/sunset.jpg` | Source photo path; relative or absolute according to `--input`. Formula-like paths receive a leading apostrophe, and bytes that are not valid Unicode are written as backslash escapes. |
| `TotalScore` | `float` | `0.6786` | Normalized composite quality score `[0.0000, 1.0000]`. |
| `Technical` | `float` | `0.9835` | Sharpness (Laplacian variance, with every photo resized to a 1024px maximum edge) + balanced exposure score. |
| `Aesthetic` | `float` | `0.3737` | Rescaled CLIP cosine similarity against `--ref_text`. |
| `Emotion` | `float` | `0.0000` | Average happiness score across detected faces `[0.0, 1.0]`. |
| `Status` | `str` | `Selected` | Selection outcome: `Selected`, `Duplicate_Suppressed`, or `Rank_Cutoff`. |

---

`Rank_Cutoff` means selection stopped before this row was considered; it does not certify that the photo is distinct. Unreadable or unscorable images are skipped and omitted from the report. The Python `export_scores_csv()` API includes `Status` only when a status mapping is supplied; unmapped paths receive `Unselected`.

<a id="supported-formats"></a>

## 🖼️ Supported Formats

| Format | Extension | Decoder | Notes |
|---|---|:---:|---|
| **JPEG** | `.jpg`, `.jpeg` | Pillow | Automatic EXIF orientation transpose |
| **PNG** | `.png` | Pillow | RGB/RGBA (alpha discarded) and normalized unsigned 16-bit grayscale |
| **WebP** | `.webp` | Pillow | Lossy and lossless WebP support |
| **BMP** | `.bmp` | Pillow | Standard uncompressed bitmaps |
| **TIFF** | `.tiff`, `.tif` | Pillow | RGB and 8-bit grayscale; unsigned 16-bit grayscale (including WhiteIsZero) is normalized. Signed/32-bit integer and floating-point grayscale are skipped. |
| **HEIC / HEIF** | `.heic`, `.heif` | Pillow with the `pillow-heif` plugin | Requires `pip install -e ".[heic]"` |

Pillow decodes every format and applies EXIF orientation; OpenCV never decodes files and only receives the resulting 8-bit BGR array for scoring. Alpha channels are discarded during RGB conversion, so transparent areas are scored by their stored color values, which are often black. Copies preserve the original source bytes. Discovery uses the listed extensions, and decoding also checks the content format. For multi-frame inputs, the first frame is used for scoring.

---

<a id="transactional-safety--security"></a>

## 🛡️ Transactional Safety & Security

Photo Curator enforces strict filesystem integrity guarantees:

1. **Staged Commit**: Files are copied into an isolated temporary folder (`.curator_stage_<random suffix>`). Only after every file is staged are they published to the destination folder via atomic hard links. On filesystems without hard links the name is reserved with `O_CREAT | O_EXCL` and the staged file is renamed over the reservation, so an album needs free space for one extra copy, not two. Photo names that become too long for the filesystem once numbered are shortened.
2. **Rollback & Recovery**: Transaction intent is recorded before filesystem changes, including backup renames and file publication. Errors, Ctrl-C, SIGTERM, and SIGHUP (closing the terminal) trigger rollback. If restoration would overwrite a concurrent file, ownership is uncertain, or rollback is interrupted, recovery backups are retained. SIGKILL and power loss cannot run rollback. Files become visible individually; this is not an atomic album snapshot for concurrent readers.
3. **Path Traversal Protection**: Manifest entries are strictly checked against directory escape (`..`, `/`).
4. **Symlink Rejection**: Manifests and tracked entries reject symlinks to prevent symlink clobbering attacks. Album photos you have locked in Finder are never replaced; the run stops and names the file. Locks on source photos (such as protected camera files) are not carried into the album.
5. **Untracked File Safety**: Photo and manifest publication use no-clobber operations. `--overwrite` permits reuse of a nonempty album and replacement of tracked files; it does not permit clobbering untracked photo destinations. The output directory must remain under the caller’s control during a run; the lock coordinates curator processes, not arbitrary external writers.
6. **Exclusive Album Writes**: An atomic lock directory beside the album (`.<album-name>.curator.lock`) rejects overlapping writers before manifest inspection. If the parent directory is not writable, as with the top level of an external drive, the lock is `.curator.lock` inside the album. It is checked before scoring and again before copying, and removed after success, failure, Ctrl-C, SIGTERM, or SIGHUP. After SIGKILL or a crash, confirm no writer is running and inspect any `.curator_backup_*` recovery directories before manually removing an abandoned lock.

CSV reports are staged before publication. Existing reports require `--overwrite`; symlinks and source-photo aliases are rejected. Allowed replacement swaps the directory entry instead of truncating the existing inode, preserving any other hard links and keeping the replaced report's permission bits; new reports get the usual umask-based permissions. Formula-like path cells are prefixed with an apostrophe for spreadsheet safety. Reports are written after the copy step, so `--preview_csv ./album/scores.csv` works for a fresh album without `--overwrite`. With `--dryrun`, the CSV is written without copying photos.

---

Original files and EXIF metadata, including any location information, are preserved in album copies. Only the advertised Pillow decoder formats are enabled. Unsigned 16-bit grayscale is scaled over 0–65535; floating-point HDR, signed or 32-bit integer grayscale, and out-of-range integer samples require explicit conversion before ingestion.

<a id="testing--development"></a>

## 🧪 Testing & Development

Run the test suite:

```bash
# Install the locked core and test dependencies
python -m pip install --upgrade uv
uv sync --frozen --extra dev

# Run the full unit and regression suite
uv run --frozen --extra dev pytest -v

# Run with verbose traceback
uv run --frozen --extra dev pytest -vv
```

Core tests mock ML inference and require no GPU or model downloads. Optional backend smoke tests run when the corresponding extras are installed.

CI tests the locked core on Ubuntu with Python 3.11–3.13 and on macOS/Windows with Python 3.12. Each core job first fails if `uv.lock` is out of date with `pyproject.toml` (`uv lock --check`), and also builds the source archive and wheel and smoke-tests the wheel and both console commands. A lint job runs Ruff and mypy. A separate Ubuntu/Python 3.12 job installs the emotion and HEIC extras. The security job audits every distinct registry package/version in the lockfile, also once a week. See [CONTRIBUTING.md](CONTRIBUTING.md) for matching local commands.

---

<a id="community--contributing"></a>

## 🤝 Community & Contributing

Contributions are warmly welcomed! Please review our community documents:

- [Contributing Guide](CONTRIBUTING.md) — Setup, code style, and PR guidelines.
- [Code of Conduct](CODE_OF_CONDUCT.md) — Community standards and enforcement.
- [Security Policy](SECURITY.md) — Vulnerability reporting and disclosure.
- [Changelog](CHANGELOG.md) — Historical release notes.

---

<a id="license--acknowledgements"></a>

## 📄 License & Acknowledgements

- Licensed under the [MIT License](LICENSE).
- **Core AI Technologies**:
  - [OpenAI CLIP](https://github.com/openai/CLIP) via [sentence-transformers](https://www.sbert.net/)
  - [DeepFace](https://github.com/serengil/deepface) by Sefik Ilkin Serengil (optional emotion detection, MIT; individual model licenses may differ)
  - [OpenCV](https://opencv.org/) & [Pillow](https://python-pillow.org/)
