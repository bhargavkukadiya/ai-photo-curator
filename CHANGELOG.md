# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [2.1.0] - 2026-12-31

### Changed

- **Technical scores change for photos smaller than 1024px.** Sharpness is now measured with every photo resized to the same 1024px maximum edge. Previously small photos were scored at their own size, so a thumbnail could look sharper than its original and be kept in its place by `--dedup_threshold`. Photos of 1024px and above score the same to within rounding.
- Export the preview CSV even when copying fails, then exit with status 1, so scores are not lost.
- Report a locked, unwritable, or invalid album, and any invalid option, before models are loaded; a rejected run no longer creates the output directory.
- Shorten photo names that would exceed the filesystem limit once numbered.
- `filter_near_duplicates()` treats `target_count=0` as "select nothing" instead of "no limit" and rejects negative counts.
- Raise the transformers floor to 5.25.0 and filelock to 4.3.0, and refresh the lockfile to resolve 34 of 35 newly published advisories. The remaining Pillow ImageMath advisory (CVE-2026-137940) has no fixed release and does not affect Photo Curator. The refreshed TensorFlow also allows the locked emotion extra on Python 3.14; the lockfile now requires Python 3.11.5+.
- Lock PyTorch 2.16.0 (previously 2.14.0) and pytest 9.2.0. On Linux, the locked PyTorch build moves from CUDA 13.0 to 13.2, which may need a newer NVIDIA driver.
- CI runs Ruff and mypy, tests the source archive, audits dependencies weekly, and sets job timeouts. `scripts/audit_lock.py` fails on packages it cannot audit and on incomplete reports, and supports accepted advisories with an expiry date.
- Rename six sample photos to match what they show, and update their scores.
- Ship a `py.typed` marker so type checkers use the package's annotations.

### Fixed

- Roll back failed commits on exFAT and FAT32 volumes. macOS changes a file's inode there on first write, so rollback disowned its own files, left truncated photos behind, and could leave a restored photo empty (its backup was kept). Publishing on filesystems without hard links also no longer needs space for a second copy of the album.
- Keep another program's file during rollback on filesystems without hard links. A file that replaced a published photo could receive the photo's old inode number and be deleted as if it were ours; its size must now match too.
- Skip any photo that cannot be decoded instead of ending the run: damaged HEIC and other files raised errors that were not caught. Photos with a malformed EXIF tag are now read and rotated normally.
- Remove the temporary folder left behind on exFAT volumes on macOS when a photo has an accented name.
- Curate to the top level of an external drive, or any directory whose parent is not writable, by placing the lock inside the album.
- Handle photos with the macOS "Locked" flag, including protected files from FAT cards: they left hidden staging folders behind and made every later `--overwrite` fail.
- Roll back when the CLI receives SIGTERM or SIGHUP, such as when the terminal is closed.
- Detect an output that is, contains, or lies inside the input when only letter case differs, and recognise tracked photos whose names differ only in case or Unicode form.
- Ignore operating-system files such as `.DS_Store` when checking whether the output is empty, and macOS `._*` sidecars during discovery.
- Replace tracebacks with clear errors for unusable paths, unreadable folders, malformed manifests, model loading failures, and file names that are not valid Unicode.
- Split legacy text manifests only at newlines, so a name containing another Unicode line separator cannot make an unrelated file look tracked.
- Disable emotion scoring for every kind of DeepFace initialization failure.
- Decode uncompressed TIFFs with a 90-degree orientation tag correctly, and stop reading 16-bit WhiteIsZero TIFFs as negatives.
- Accept arrays with more than four channels of any size in `technical_score()`.
- Fail the Windows CI job when its tests fail; PowerShell reported only the last command of each step.
- Cover ranking order, scoring weights, `--dedup_threshold`, `--no_deepface`, CLIP and DeepFace arguments, and pixel-level decoding in tests, and repair two tests that could not fail.

## [2.0.0] - 2026-10-24

### Breaking Changes

- Python 3.11 or later is required; Python 3.9 and 3.10 are no longer supported.
- OpenCV now uses `opencv-contrib-python-headless`. Existing environments need the [OpenCV migration steps](README.md#upgrading-an-existing-environment), including upgrading DeepFace before removing the old OpenCV package.
- `technical_score()` accepts only `uint8` arrays. Use `load_image()` for supported image conversion; floating-point HDR and signed or 32-bit integer grayscale inputs require explicit conversion.
- The Python `export_scores_csv()` API requires `overwrite=True` to replace an existing report and rejects symlinks and paths that alias input photos.
- Legacy overrides through `album_selector.DeepFace` and `album_selector.DEEPFACE_AVAILABLE` no longer affect `emotion_score()`. Inject a backend through `photo_curator.scoring.DeepFace`; availability overrides must target `photo_curator.scoring.DEEPFACE_AVAILABLE`.
- Earlier curated albums nested inside the input are skipped during discovery. An input directory that is itself an album is still scanned.
- `load_image()` limits decoding to the [supported formats](README.md#supported-formats). Files with supported extensions but unsupported content, such as GIF data in a `.jpg` file, are skipped.

### Changed

- Require Python 3.11+ to remove vulnerable legacy dependency branches; refresh the lockfile and enforce security floors for core and optional backends.
- Initialize DeepFace lazily. The emotion extra installs TensorFlow (`keras`, `tf-keras`), which DeepFace 0.0.102+ selects ahead of PyTorch and ONNX Runtime; set `DEEPFACE_BACKEND_ENGINE` to choose another backend.
- Use `pyproject.toml` as the single source of package metadata, retaining `setup.py` as a compatibility shim.
- Keep selected deduplication embeddings unit-normalized in one preallocated matrix; selecting 5,000 distinct photos drops from ~3.7s to ~0.2s.
- Skip DeepFace entirely when `--weight_emotion` is 0, since it cannot affect ranking.
- Dependabot now updates `uv.lock` (uv ecosystem), and CI fails when the lockfile is out of date with `pyproject.toml`.
- Raise the Pillow floor to 13.0.0 and filelock to 4.2.1, and lock certifi 2026.10.23 and setuptools 84.2.1 (build floor 84.1.0), resolving newly published advisories against the previously locked versions, including PYSEC-2026-4320 in certifi.
- Depend on `opencv-contrib-python-headless` instead of `opencv-python`, and require deepface 0.0.102+ in the emotion and all extras, so a single OpenCV distribution owns the `cv2` files; with both installed, removing either one broke core scoring. Existing pip and uv environments need a one-time migration: see [Upgrading an Existing Environment](README.md#upgrading-an-existing-environment).
- Exclude deepface 0.0.103 from the emotion and all extras: it imports `werkzeug` from its core modules but declares it only in its `api` extra, so DeepFace fails to initialize.

### Fixed

- Include test fixtures, validation scripts, the dependency lockfile, sample photos and scores, supporting documentation, and the linked GitHub workflows and templates in the source archive so tests and documented examples work outside the checkout.
- Record backup and publication intent before filesystem mutations so interrupts after successful operations can be reconciled safely.
- Publish manifests and restore backups without clobbering concurrent files; retain recovery files if rollback is incomplete or ownership is uncertain.
- Independently reject non-regular JSON and legacy manifest paths.
- Stage CSV reports, enforce overwrite policy during publication, reject photo aliases and symlinks, and replace reports without truncating other hard links.
- Restrict image decoder formats; normalize unsigned 16-bit grayscale before RGB conversion and reject signed or 32-bit integer TIFFs using their encoded sample type.
- Remove exact duplicate embeddings at cosine threshold 1.0 despite floating-point roundoff.
- Normalize large finite scoring weights without overflow and reject non-finite component scores.
- Reject empty image arrays with a clear `ValueError` before technical scoring.
- Reject non-uint8 arrays in `technical_score` instead of silently misscoring them (uint16 mid-gray scored 0.0, floats crashed OpenCV); score gray+alpha arrays from their gray channel.
- Configure logging only when the CLI runs, so importing `photo_curator` no longer installs a root handler.
- Give new preview CSVs umask-default permissions instead of owner-only `0600`, and keep a replaced report's mode.
- Assert specific validation messages in CLI tests; several previously passed on unrelated errors such as a missing relative input path or an unparseable device string.
- Report missing or ambiguous wheel artifacts before attempting the wheel smoke-test installation.
- Document canonical CSV parent paths for prevalidated exports and cover parent symlink redirection with a regression test.
- Correct safety, memory, and DeepFace package-license documentation; clarify EXIF preservation and CSV cutoff semantics.
- Correct the CLIP download size (~605 MB), the 1.0.0 deduplication description, and the decoder table (Pillow decodes every format; OpenCV only scores arrays); document alpha discarding, Pillow's decompression-bomb warning band, and the CI lockfile check.
- Align diagrams, CLI/CSV references, contributor commands, and CI coverage with the current implementation; replace noreply email contacts with private reporting instructions.

### Added

- Regression tests for interrupted operations, concurrent writers, source aliases, high-bit-depth decoding, and scoring boundaries.
- CI jobs for frozen dependency resolution, all-lockfile vulnerability auditing, optional backends, and built-wheel smoke checks.

## [1.0.0] - 2026-09-07

### Added

- **Initial Release of AI Photo Curator**: Production-grade, AI-powered photo selector that curates, ranks, and deduplicates large photo collections for albums with transactional filesystem safety.
- **Multi-Signal AI Quality Engine**:
  - **Technical Quality (40%)**: Canonical Laplacian variance edge sharpness scoring combined with normalized luminance exposure balance. Multichannel-safe for 2D grayscale, 3D single-channel, 3-channel BGR, and 4-channel BGRA arrays.
  - **Aesthetic Quality (40%)**: Batched OpenAI CLIP (`ViT-B/32`) cosine similarity scored against configurable semantic reference text prompts.
  - **Facial Emotion Detection (20%, optional)**: DeepFace facial expression analysis prioritizing genuine smiles and positive emotion.
  - **Dynamic Weight Fusion**: Normalized quality scoring with automatic rebalancing when emotion detection is disabled or unavailable.
- **Vectorized Near-Duplicate Deduplication**:
  - Accelerated burst-shot deduplication comparing each candidate against all selected embeddings with one batched `sentence_transformers.util.cos_sim` call; historical benchmark results are documented in the README.
- **Memory-Bounded Image Ingestion**:
  - Post-decode memory downscaling (capped at 1024px max-edge) using Lanczos interpolation, reducing retained dual-buffer memory per 48MP photo by >98% (~288 MB to ~4.72 MB combined) and preventing batch memory accumulation.
- **Robust Two-Phase Transactional Commit**:
  - Isolated temporary directory staging (`.curator_stage_*`) before publication. Exclusive stream copies can be visible as partial files during commit.
  - Non-destructive JSON manifest tracking (`.curator_manifest.json`) with path-traversal safeguards and symlink rejection.
  - Untracked destination collision rejection to prevent clobbering user files.
  - Atomic hard links where supported, with `O_CREAT | O_EXCL` exclusive streaming copy and metadata preservation (`copystat`) on filesystems without hard links.
- **Exclusive Cross-Process Directory Locking**:
  - Atomic directory lock (`.<album>.curator.lock`) placed beside the target album to reject concurrent writers prior to manifest reading or staging.
- **Interrupt-Safe Rollback & Recovery Retention**:
  - Transaction commit phase catches `BaseException` to attempt rollback on `SIGINT` (Ctrl-C) or `SystemExit`.
  - Retention of `.curator_backup_*` recovery files when rollback is interrupted or fails, for manual recovery. Abrupt process termination and power loss require separate recovery handling.
- **Dry-Run & Preview CSV Export**:
  - Actionable CSV reports with detailed quality metrics and explicit status classifications (`Selected`, `Duplicate_Suppressed`, `Rank_Cutoff`), safely exported after photo copying.
- **Hardware Acceleration**:
  - Explicit device routing for Apple Silicon (`mps`), NVIDIA CUDA (`cuda`), and multi-core `cpu`.
- **Packaging & Dual CLI Entrypoints**:
  - Packaged as `ai-photo-curator` with console script entrypoints `ai-photo-curator` and backward-compatible `photo-curator`.
  - Backward-compatibility proxy `album_selector.py` for legacy scripts.
- **Deterministic Dependencies**:
  - Tracked `uv.lock` for exact dependency resolution and fast cross-platform environment synchronization.
- **Comprehensive In-Memory Test Suite**:
  - 95 unit and integration tests executing with mocked neural models in under 8 seconds.

[Unreleased]: https://github.com/bhargavkukadiya/ai-photo-curator/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/bhargavkukadiya/ai-photo-curator/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/bhargavkukadiya/ai-photo-curator/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/bhargavkukadiya/ai-photo-curator/releases/tag/v1.0.0
