"""Command line interface and orchestration for photo_curator."""

from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from photo_curator.models import (
    DEEPFACE_AVAILABLE,
    DEFAULT_WEIGHT_AESTHETIC,
    DEFAULT_WEIGHT_EMOTION,
    DEFAULT_WEIGHT_TECHNICAL,
    LEGACY_MANIFEST_FILENAME,
    MANIFEST_FILENAME,
    ScoredImage,
    get_deepface,
)
from photo_curator.scoring import (
    aesthetic_score_batch,
    calculate_total_score,
    emotion_score,
    encode_reference_text,
    is_image_file,
    load_clip_model,
    load_image,
    technical_score,
)
from photo_curator.selection import filter_near_duplicates
from photo_curator.storage import (
    album_has_content,
    album_lock_paths,
    check_album_ready,
    copy_top_images,
    export_scores_csv,
    file_identity,
)

logger = logging.getLogger(__name__)

# How long repeated termination signals are ignored so a rollback can finish.
_ROLLBACK_GRACE_SECONDS = 10.0


def _is_curator_album(directory: Path) -> bool:
    """Whether *directory* holds a curator manifest from a previous run."""
    return any(
        (directory / name).is_file()
        for name in (MANIFEST_FILENAME, LEGACY_MANIFEST_FILENAME)
    )


def _is_same_directory(first: Path, second: Path) -> bool:
    """Compare directories by identity, so spelling and letter case do not matter."""
    if first == second:
        return True
    try:
        return first.samefile(second)
    except OSError:
        return False


def _is_within(path: Path, directory: Path) -> bool:
    """Whether resolved *path* is *directory* or lies below it."""
    return any(_is_same_directory(p, directory) for p in (path, *path.parents))


def _reject_unusable_location(path: Path) -> None:
    """Raise OSError if a resolved *path* loops or lies below an existing file.

    Python 3.13+ resolves a symlink loop to the link itself without an error, and
    Windows reports a path below a file as merely missing.
    """
    if path.is_symlink() or path.parent.is_symlink():
        raise OSError("symlink loop")
    for parent in path.parents:
        if parent.exists():
            if not parent.is_dir():
                raise NotADirectoryError(f"'{parent}' is not a directory")
            return


def _discover_images(input_path: Path, output_path: Path) -> list[Path]:
    """Collect supported images below *input_path* in a stable order.

    Skips the output directory and albums from earlier runs: their copies would
    otherwise compete with the originals. Unreadable folders are reported and
    skipped rather than ending the run, and so are files that cannot be checked.
    """

    def report(error: OSError) -> None:
        logger.warning("Skipping unreadable folder: %s", error)

    def is_candidate(path: Path) -> bool:
        # "._photo.jpg" files hold macOS metadata, not image data.
        if path.name.startswith("._") or not is_image_file(path):
            return False
        try:
            return path.is_file() and not (
                output_nested
                and path.is_symlink()
                and _is_within(path.resolve(), output_path)
            )
        except (OSError, RuntimeError) as e:
            logger.warning("Skipping unreadable file: %s", e)
            return False

    output_nested = _is_within(output_path, input_path.resolve())
    images: list[Path] = []
    for root, folders, names in os.walk(input_path, onerror=report):
        folder = Path(root)
        if output_nested and _is_same_directory(folder, output_path):
            folders.clear()
            continue
        try:
            if folder != input_path and _is_curator_album(folder):
                logger.info(
                    "Skipping previously curated album inside input: %s", folder
                )
                folders.clear()
                continue
        except OSError as e:
            report(e)
            folders.clear()
            continue
        images.extend(filter(is_candidate, (folder / name for name in names)))
    return sorted(images)


@contextmanager
def _exit_on_termination() -> Iterator[None]:
    """Turn SIGTERM and SIGHUP into SystemExit so an album commit can roll back.

    Python's default handling ends the process without cleanup. Signals that the
    caller already handles or ignores (such as under nohup) are left alone.
    """
    first_signal: float | None = None

    def terminate(number: int, _frame: object) -> None:
        # Repeats that arrive at once must not interrupt the rollback. Later ones
        # must work, because Python can discard an exception raised in __del__.
        nonlocal first_signal
        now = time.monotonic()
        if first_signal is None or now - first_signal > _ROLLBACK_GRACE_SECONDS:
            first_signal = now
            raise SystemExit(128 + number)

    previous = {}
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is None or signal.getsignal(number) is not signal.SIG_DFL:
            continue
        try:
            previous[number] = signal.signal(number, terminate)
        except ValueError:  # Not in the main thread
            break
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def main() -> None:
    """Parse arguments, score images, and copy the best ones."""
    with _exit_on_termination():
        _run()


def _run() -> None:
    # Configure logging only for CLI runs so importing the package has no side effects.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="AI-based photo selector for albums.",
    )
    parser.add_argument("--input", required=True, help="Input folder with photos")
    parser.add_argument(
        "--output", required=True, help="Output folder for selected photos"
    )
    parser.add_argument(
        "--target",
        type=int,
        default=200,
        help="Number of photos to select (default: 200)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for CLIP inference (default: 32)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device: cpu, cuda, or mps (default: cpu)",
    )
    parser.add_argument(
        "--preview_csv",
        default=None,
        help="Optional: save all scores to a CSV, written after the copy step",
    )
    parser.add_argument(
        "--dryrun",
        action="store_true",
        help="Only score and preview; do not copy photos",
    )
    parser.add_argument(
        "--no_deepface",
        action="store_true",
        help="Disable DeepFace emotion scoring",
    )
    parser.add_argument(
        "--ref_text",
        default="a beautiful photograph",
        help="Reference text for CLIP aesthetic scoring (default: 'a beautiful photograph')",
    )
    parser.add_argument(
        "--weight_technical",
        type=float,
        default=DEFAULT_WEIGHT_TECHNICAL,
        help=f"Weight for technical quality score (default: {DEFAULT_WEIGHT_TECHNICAL})",
    )
    parser.add_argument(
        "--weight_aesthetic",
        type=float,
        default=DEFAULT_WEIGHT_AESTHETIC,
        help=f"Weight for aesthetic quality score (default: {DEFAULT_WEIGHT_AESTHETIC})",
    )
    parser.add_argument(
        "--weight_emotion",
        type=float,
        default=DEFAULT_WEIGHT_EMOTION,
        help=f"Weight for emotion score; 0 skips DeepFace entirely (default: {DEFAULT_WEIGHT_EMOTION})",
    )
    parser.add_argument(
        "--dedup_threshold",
        type=float,
        default=None,
        help="Optional cosine similarity threshold [0.0-1.0] to suppress near-duplicates (e.g. 0.90)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reuse a non-empty album and replace tracked photos or an existing preview CSV; untracked photo collisions are rejected",
    )
    args = parser.parse_args()

    # --- Input validation ---------------------------------------------------
    input_path = Path(args.input)
    try:
        input_is_directory = input_path.is_dir()
    except OSError as e:
        parser.error(f"Input path cannot be used: {e}")
    if not input_is_directory:
        parser.error(f"Input path does not exist or is not a directory: {input_path}")

    if args.target <= 0:
        parser.error(f"--target must be a positive integer, got {args.target}")

    if args.batch_size <= 0:
        parser.error(f"--batch_size must be a positive integer, got {args.batch_size}")

    # Validate weights are finite non-negative floats
    for name, val in [
        ("--weight_technical", args.weight_technical),
        ("--weight_aesthetic", args.weight_aesthetic),
        ("--weight_emotion", args.weight_emotion),
    ]:
        if not math.isfinite(val) or val < 0:
            parser.error(f"{name} must be a finite non-negative number, got {val}")

    if args.dedup_threshold is not None:
        if not math.isfinite(args.dedup_threshold) or not (
            0.0 <= args.dedup_threshold <= 1.0
        ):
            parser.error(
                f"--dedup_threshold must be a finite number between 0.0 and 1.0, got {args.dedup_threshold}"
            )

    # Validate torch device early
    try:
        device = torch.device(args.device)
        torch.zeros(1, device=device)
    except (RuntimeError, AssertionError, ValueError) as e:
        parser.error(f"Invalid or unavailable --device '{args.device}': {e}")

    # A zero emotion weight cannot affect ranking, so skip the costly backend.
    use_deepface = (
        (not args.no_deepface) and DEEPFACE_AVAILABLE and args.weight_emotion > 0
    )

    def check_weights() -> None:
        if args.weight_technical + args.weight_aesthetic > 0 or use_deepface:
            return
        if args.weight_emotion > 0:
            parser.error(
                "Sum of active scoring weights must be greater than 0. "
                "Emotion scoring is disabled/unavailable, but technical and aesthetic weights are 0."
            )
        parser.error("Sum of active scoring weights must be greater than 0.")

    check_weights()

    resolved_input = input_path.resolve()
    try:
        output_path = Path(args.output).resolve()
        _reject_unusable_location(output_path)
        with suppress(FileNotFoundError):
            output_path.lstat()
        output_has_content = output_path.is_dir() and album_has_content(output_path)
        output_has_symlink = any(
            (output_path / name).is_symlink()
            for name in (MANIFEST_FILENAME, LEGACY_MANIFEST_FILENAME)
        )
    except (OSError, RuntimeError) as e:  # RuntimeError: symlink loop before 3.13
        parser.error(f"--output path '{args.output}' cannot be used: {e}")

    if output_path.exists() and not output_path.is_dir():
        parser.error(f"--output path '{output_path}' exists and is not a directory.")

    if _is_within(resolved_input, output_path):
        parser.error(
            f"--output path '{output_path}' cannot be the input directory or an ancestor of the input directory."
        )

    if output_has_symlink:
        parser.error(
            f"Manifest file in '{output_path}' is a symlink. Refusing to operate."
        )

    if not args.dryrun and not args.overwrite and output_has_content:
        parser.error(
            f"Output directory '{output_path}' is not empty. "
            "Specify --overwrite to allow writing to it."
        )

    # Validate preview CSV path
    if args.preview_csv:
        raw_csv_path = Path(args.preview_csv).absolute()
        try:
            if raw_csv_path.is_symlink():
                parser.error("--preview_csv must not be a symlink.")
            csv_path = raw_csv_path.parent.resolve() / raw_csv_path.name
            _reject_unusable_location(csv_path)
            if csv_path.is_dir():
                parser.error(
                    f"--preview_csv path '{csv_path}' is a directory, not a file."
                )
            csv_identity = file_identity(csv_path)
        except (OSError, RuntimeError) as e:
            parser.error(f"--preview_csv path '{raw_csv_path}' cannot be used: {e}")
        if csv_path.name in (MANIFEST_FILENAME, LEGACY_MANIFEST_FILENAME):
            parser.error(
                f"--preview_csv path '{csv_path}' conflicts with the internal curator manifest."
            )
        # Compare paths, because the output may not exist yet, and ignore case,
        # because on many filesystems both spellings are the same file.
        report_key = str(csv_path).casefold()
        if report_key in {
            str(p).casefold() for p in (output_path, *output_path.parents)
        }:
            parser.error(
                f"--preview_csv path '{csv_path}' conflicts with the output directory."
            )
        occupied = {str(p).casefold() for p in (csv_path, *csv_path.parents)}
        if any(str(p).casefold() in occupied for p in album_lock_paths(output_path)):
            parser.error(
                f"--preview_csv path '{csv_path}' conflicts with the album lock."
            )
        if is_image_file(csv_path):
            parser.error(
                f"--preview_csv path '{csv_path}' conflicts with an image file extension."
            )
        if csv_identity is not None and not args.overwrite:
            parser.error(
                f"--preview_csv file '{csv_path}' already exists. Specify --overwrite to replace it."
            )

    # --- Collect images -----------------------------------------------------
    images = _discover_images(input_path, output_path)
    if not images:
        logger.error("No supported images found in %s", input_path)
        sys.exit(1)

    # Prevent preview CSV collision with collected source images
    if args.preview_csv:
        for img_p in images:
            if img_p.resolve() == csv_path or (
                csv_path.exists() and csv_path.samefile(img_p)
            ):
                parser.error(
                    f"--preview_csv path '{csv_path}' conflicts with an input photo ({img_p.name})."
                )

    if use_deepface:
        use_deepface = get_deepface() is not None
        check_weights()

    # Find a locked, invalid, or unwritable album before the slow work starts.
    if not args.dryrun:
        try:
            check_album_ready(output_path, overwrite=args.overwrite)
        except RuntimeError as e:
            logger.error("Cannot write the album: %s", e)
            sys.exit(1)

    logger.info("Found %d images.", len(images))

    # --- Load models --------------------------------------------------------
    try:
        clip_model = load_clip_model(device=args.device)
        ref_embedding = encode_reference_text(clip_model, text=args.ref_text)
    except Exception as e:
        logger.error("Could not load the CLIP model: %s", e)
        sys.exit(1)

    # --- Score images in batches --------------------------------------------
    scored_images: list[ScoredImage] = []
    need_embeddings = args.dedup_threshold is not None

    for i in tqdm(range(0, len(images), args.batch_size), desc="Scoring Batches"):
        batch_paths = images[i : i + args.batch_size]
        batch_pil: list[Image.Image] = []
        batch_cv: list[np.ndarray] = []
        valid_paths: list[Path] = []

        for p in batch_paths:
            pil_img, cv_img = load_image(p)
            if pil_img is not None and cv_img is not None:
                batch_pil.append(pil_img)
                batch_cv.append(cv_img)
                valid_paths.append(p)

        if not batch_pil:
            continue

        # Batch aesthetic scoring via CLIP
        try:
            batch_aes_scores, batch_embs = aesthetic_score_batch(
                batch_pil,
                clip_model,
                ref_embedding,
                batch_size=args.batch_size,
            )
        except RuntimeError as e:
            logger.error("Aesthetic scoring aborted: %s", e)
            sys.exit(1)

        # Technical and emotion scoring per valid image in the batch
        for p, cv_img, aes, emb in zip(
            valid_paths,
            batch_cv,
            batch_aes_scores,
            batch_embs,
            strict=True,
        ):
            try:
                tech = technical_score(cv_img)
                emo = emotion_score(cv_img, deepface_enabled=use_deepface)

                total = calculate_total_score(
                    technical=tech,
                    aesthetic=aes,
                    emotion=emo,
                    weight_technical=args.weight_technical,
                    weight_aesthetic=args.weight_aesthetic,
                    weight_emotion=args.weight_emotion,
                    emotion_active=use_deepface,
                )

                saved_emb = emb.detach().cpu() if need_embeddings else None

                scored_images.append(
                    ScoredImage(
                        path=p,
                        total=total,
                        technical=tech,
                        aesthetic=aes,
                        emotion=emo,
                        embedding=saved_emb,
                    )
                )
            except Exception as e:
                logger.warning("Error scoring %s: %s", p.name, e)

    # --- Check for successfully scored images -------------------------------
    if not scored_images:
        logger.error("No images were successfully read and scored.")
        sys.exit(1)

    # --- Sort by total score (descending) -----------------------------------
    scored_images.sort(key=lambda s: s.total, reverse=True)

    # --- Deduplication / Selection ------------------------------------------
    selected_images, suppressed_paths = filter_near_duplicates(
        scored_images,
        threshold=args.dedup_threshold,
        target_count=args.target,
        return_suppressed=True,
    )

    # --- Copy top images ----------------------------------------------------
    failed = False
    if not args.dryrun:
        try:
            copy_top_images(selected_images, output_path, overwrite=args.overwrite)
        except (OSError, RuntimeError, ValueError) as e:
            # Still export the report below: scoring may have taken hours.
            logger.error("Failed to complete copying: %s", e)
            failed = True
    else:
        logger.info(
            "Dry run complete. Selected %d images. No files were copied.",
            len(selected_images),
        )

    # --- Optional CSV export (includes full ranking and selection status) ---
    if args.preview_csv:
        selected_set = {s.path for s in selected_images}
        statuses = {}
        for s in scored_images:
            if s.path in selected_set:
                statuses[s.path] = "Selected"
            elif s.path in suppressed_paths:
                statuses[s.path] = "Duplicate_Suppressed"
            else:
                statuses[s.path] = "Rank_Cutoff"
        try:
            export_scores_csv(
                scored_images,
                csv_path,
                statuses=statuses,
                overwrite=args.overwrite,
                protected_paths=images,
                expected_identity=csv_identity,
            )
        except (OSError, RuntimeError, ValueError) as e:
            logger.error("Failed to export preview CSV: %s", e)
            failed = True

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
