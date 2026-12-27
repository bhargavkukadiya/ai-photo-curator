"""Filesystem operations, transactional staging, and manifest management."""

from __future__ import annotations

import csv
import errno
import json
import logging
import os
import secrets
import shutil
import stat
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from photo_curator.models import (
    LEGACY_MANIFEST_FILENAME,
    MANIFEST_FILENAME,
    ScoredImage,
)

logger = logging.getLogger(__name__)

FileIdentity = tuple[int, int]
_UNVALIDATED = object()

# Lock used inside the album when its parent directory cannot hold one.
_INNER_LOCK_NAME = ".curator.lock"
_MAX_NAME_BYTES = 255
# Files an operating system adds by itself; they do not make an output "in use".
_OS_METADATA_NAMES = frozenset(
    {
        ".DS_Store",
        ".localized",
        ".fseventsd",
        ".Spotlight-V100",
        ".TemporaryItems",
        ".Trashes",
        "$RECYCLE.BIN",
        "System Volume Information",
        "Thumbs.db",
        "desktop.ini",
        "lost+found",
    }
)


def file_identity(path: Path) -> FileIdentity | None:
    """Snapshot device/inode identity without following symlinks, not contents."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode):
        raise RuntimeError(f"File '{path}' is a symlink. Refusing to proceed.")
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError(f"Path '{path}' exists and is not a regular file.")
    return info.st_dev, info.st_ino


@dataclass
class _Publication:
    path: Path
    identity: FileIdentity | None = None
    size: int = 0
    reserving: bool = False


def _publish_new_file(
    source: Path, destination: Path, journal: list[_Publication]
) -> None:
    """Publish to a vacant slot, recording intent before any mutation.

    Hard-link ownership can be reconciled even if interruption occurs after the
    syscall. Filesystems without hard links (exFAT, FAT32) instead reserve the
    name exclusively with an empty file and rename *source* over it, so nothing
    is copied twice and no partial photo is ever visible. *source* may therefore
    be consumed. Another program that writes to a reserved name in the moment
    before the rename loses that write, so the album directory must stay under
    the caller's control while it is being updated.
    """
    intent = _Publication(
        destination, identity=file_identity(source), size=source.lstat().st_size
    )
    journal.append(intent)
    try:
        os.link(source, destination)
        return
    except FileExistsError as e:
        journal.remove(intent)
        raise RuntimeError(
            f"Destination file '{destination}' already exists. "
            "Refusing to overwrite untracked file."
        ) from e
    except OSError:
        pass  # Filesystems without hard links use an exclusive reservation.

    intent.reserving = True
    try:
        fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as e:
        journal.remove(intent)
        raise RuntimeError(
            f"Destination file '{destination}' already exists. "
            "Refusing to overwrite untracked file."
        ) from e
    except OSError:
        journal.remove(intent)
        raise
    os.close(fd)
    # Never replace a file that already has content: another program put it
    # there. The reservation's inode is not recorded, because the rename frees
    # it and another program's next file may receive the same number.
    if file_identity(destination) is None or destination.lstat().st_size:
        raise RuntimeError(f"Destination file '{destination}' changed during commit.")
    os.replace(source, destination)


def _remove_publication(intent: _Publication) -> None:
    current = file_identity(intent.path)
    if current is None:
        return
    size = intent.path.lstat().st_size
    # The name was vacant when it was reserved, and an empty file holds nothing
    # to lose, so an interrupted reservation is safe to remove.
    empty_reservation = intent.reserving and not size
    # An inode number alone is not proof: if another program deleted the
    # published file, its next file may have been given the same number.
    published = current == intent.identity and size == intent.size
    if not published and not empty_reservation:
        raise RuntimeError(
            f"Ownership of '{intent.path}' is uncertain; retaining recovery files."
        )
    intent.path.unlink()


def _restore_backup(backup: Path, destination: Path) -> None:
    """Restore without clobbering a file created by another program."""
    journal: list[_Publication] = []
    try:
        _publish_new_file(backup, destination, journal)
    except BaseException:
        # A backup that is gone was already renamed into place, so the
        # destination now holds the only copy and must be kept.
        if backup.exists():
            for intent in journal:
                _remove_publication(intent)
        raise
    backup.unlink(missing_ok=True)


_STAGED_REPORT_FLAGS = (
    os.O_CREAT
    | os.O_EXCL
    | os.O_WRONLY
    | getattr(os, "O_BINARY", 0)  # Windows: no CRT newline translation
    | getattr(os, "O_NOFOLLOW", 0)
)


def _create_staged_report(directory: Path, mode: int) -> tuple[int, Path]:
    """Exclusively create a hidden staging file before any content is written.

    *mode* is passed to open(), so the kernel applies the caller's umask (and
    any default ACL) without this process reading or changing the umask, which
    other threads share. Use 0o666 for an ordinary new file and 0o600 when the
    contents must stay private until permissions are finalized.
    """
    for _ in range(100):
        path = directory / f".curator_csv_{secrets.token_hex(8)}"
        try:
            return os.open(path, _STAGED_REPORT_FLAGS, mode), path
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not create a unique staging file in '{directory}'.")


def _check_csv_sources(csv_path: Path, protected_paths: Sequence[Path]) -> None:
    for source in protected_paths:
        if source.resolve() == csv_path or (
            csv_path.exists() and source.exists() and csv_path.samefile(source)
        ):
            raise RuntimeError(
                f"Preview CSV '{csv_path}' conflicts with an input photo ({source.name})."
            )


def export_scores_csv(
    scored_images: list[ScoredImage],
    csv_path: Path,
    statuses: dict[Path, str] | None = None,
    *,
    overwrite: bool = False,
    protected_paths: Sequence[Path] = (),
    expected_identity: FileIdentity | None | object = _UNVALIDATED,
) -> None:
    """Stage a report and publish it without truncating existing inodes.

    Existing destinations require overwrite=True. Source-photo aliases and
    symlinks are rejected; protected_paths extends protection to unscored inputs.
    expected_identity can preserve the destination inode identity checked before
    scoring. When supplying expected_identity (including None for an absent
    file), callers must canonicalize the parent before taking that snapshot:
    csv_path = csv_path.parent.resolve() / csv_path.name. The parent is not
    resolved again here, so redirection through a symlink after validation is
    rejected. Status is included only when statuses is supplied, with Unselected
    as the default for unmapped paths. Names that are not valid Unicode are
    written with backslash escapes.
    """
    csv_path = csv_path.absolute()
    if expected_identity is _UNVALIDATED:
        csv_path = csv_path.parent.resolve() / csv_path.name
    if csv_path.parent.resolve() != csv_path.parent:
        raise RuntimeError(
            f"Preview CSV parent '{csv_path.parent}' resolves through a symlink."
        )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    protected = [s.path for s in scored_images] + list(protected_paths)
    _check_csv_sources(csv_path, protected)
    current = file_identity(csv_path)
    if expected_identity is _UNVALIDATED:
        expected_identity = current
    if current != expected_identity or (current is not None and not overwrite):
        raise RuntimeError(
            f"Preview CSV '{csv_path}' already exists or changed during scoring."
        )
    # A replacement keeps the permissions of the report it replaces, applied
    # only after writing; until then it stays owner-only so a private report is
    # never exposed through a broader umask default. A new report keeps the
    # umask-derived mode it was created with.
    replaced_mode = (
        stat.S_IMODE(csv_path.lstat().st_mode) if current is not None else None
    )
    fd, staged = _create_staged_report(
        csv_path.parent, 0o666 if replaced_mode is None else 0o600
    )
    journal: list[_Publication] = []
    try:
        with open(
            fd,
            "w",
            newline="",
            encoding="utf-8",
            errors="backslashreplace",
            closefd=True,
        ) as f:
            writer = csv.writer(f)
            header = ["Path", "TotalScore", "Technical", "Aesthetic", "Emotion"]
            if statuses is not None:
                header.append("Status")
            writer.writerow(header)
            for s in scored_images:
                row = [
                    ("'" + str(s.path))
                    if str(s.path).startswith(("=", "+", "-", "@", "\t", "\r"))
                    else str(s.path),
                    f"{s.total:.4f}",
                    f"{s.technical:.4f}",
                    f"{s.aesthetic:.4f}",
                    f"{s.emotion:.4f}",
                ]
                if statuses is not None:
                    row.append(statuses.get(s.path, "Unselected"))
                writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        if replaced_mode is not None:
            os.chmod(staged, replaced_mode)
        if csv_path.parent.resolve() != csv_path.parent:
            raise RuntimeError("Preview CSV parent changed during export.")
        _check_csv_sources(csv_path, protected)
        if file_identity(csv_path) != expected_identity:
            raise RuntimeError(f"Preview CSV '{csv_path}' changed during export.")
        if expected_identity is None:
            _publish_new_file(staged, csv_path, journal)
        else:
            os.replace(staged, csv_path)
    except BaseException:
        for intent in journal:
            _remove_publication(intent)
        raise
    finally:
        staged.unlink(missing_ok=True)
    logger.info("Preview CSV saved to %s", csv_path)


def album_has_content(album: Path) -> bool:
    """Whether *album* holds anything besides metadata an operating system adds."""
    return album.exists() and any(
        entry.name not in _OS_METADATA_NAMES
        and entry.name != _INNER_LOCK_NAME
        and not entry.name.startswith("._")
        for entry in album.iterdir()
    )


def album_lock_paths(album: Path) -> tuple[Path, Path]:
    """Return the preferred lock path beside *album* and the fallback inside it."""
    inner = album / _INNER_LOCK_NAME
    # A filesystem root has no name and nothing beside it.
    beside = album.parent / f".{album.name}.curator.lock" if album.name else inner
    return beside, inner


@contextmanager
def _album_lock(album: Path) -> Iterator[None]:
    """Hold the exclusive, cross-process lock for an existing album directory.

    The lock lives beside the album. If the parent cannot hold it (the top level
    of a mounted drive, a filesystem root, or an album name near the length
    limit) it is created inside the album instead. Both places are checked, so
    writers with different permissions on the parent still exclude each other.
    """
    beside, inner = album_lock_paths(album)

    def locked(path: Path) -> RuntimeError:
        return RuntimeError(
            f"Output directory '{album}' is locked by another writer. "
            f"If the writer was terminated, inspect recovery files and remove "
            f"the abandoned lock directory '{path}' before retrying."
        )

    held = beside
    try:
        beside.mkdir()
    except FileExistsError as e:
        raise locked(beside) from e
    except OSError as beside_error:
        held = inner
        try:
            inner.mkdir()
        except FileExistsError as e:
            raise locked(inner) from e
        except OSError as e:
            raise RuntimeError(
                f"Cannot create a lock for output directory '{album}': "
                f"{beside_error}; {e}"
            ) from e
    try:
        # Each writer creates its own lock before looking for the other one, so
        # two simultaneous writers can both back off but never both proceed.
        other = inner if held == beside else beside
        with suppress(OSError):
            if other != held and other.lstat():
                raise locked(other)
        yield
    finally:
        held.rmdir()


def check_album_ready(output_path: Path, *, overwrite: bool = False) -> None:
    """Raise RuntimeError if copy_top_images could not use *output_path* now.

    Creates the directory, briefly takes the album lock, validates the existing
    manifest and tracked files, and tests that the album is writable, so callers
    can fail before slow work. Directories it created are removed on failure.
    copy_top_images repeats every check when it runs.
    """
    output_path = output_path.resolve()
    created: list[Path] = []
    try:
        for path in (output_path, *output_path.parents):
            if path.exists():
                break
            created.append(path)
        output_path.mkdir(parents=True, exist_ok=True)
        with _album_lock(output_path):
            _read_previous_album(output_path, overwrite=overwrite)
            # The lock may live beside the album, so test writing inside it too.
            os.rmdir(tempfile.mkdtemp(dir=output_path, prefix=".curator_stage_"))
    except BaseException as e:
        for path in created:
            with suppress(OSError):
                path.rmdir()
        if isinstance(e, OSError):
            raise RuntimeError(
                f"Cannot use output directory '{output_path}': {e}"
            ) from e
        raise


def copy_top_images(
    images: list[ScoredImage],
    output_path: Path,
    *,
    overwrite: bool = False,
) -> int:
    """Copy an album under an exclusive, cross-process directory lock.

    A competing writer fails before reading the manifest. The lock normally lives
    beside the album, or inside it when the parent is not writable. After an
    uncatchable process termination, remove the abandoned lock directory only
    after confirming that no writer is running and inspecting recovery files.
    """
    output_path = output_path.resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    with _album_lock(output_path):
        return _copy_top_images_locked(images, output_path, overwrite=overwrite)


def _read_manifest_entries(output_path: Path) -> list[object]:
    """Return the raw entries of the current or legacy manifest, if any."""
    manifest_file = output_path / MANIFEST_FILENAME
    legacy_manifest_file = output_path / LEGACY_MANIFEST_FILENAME
    if manifest_file.exists():
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("files"), list):
                return data["files"]
            if isinstance(data, list):
                return data
            raise ValueError("Invalid manifest structure")
        except (OSError, ValueError) as e:
            raise RuntimeError(
                f"Failed to read/parse manifest '{manifest_file}': {e}"
            ) from e
    if legacy_manifest_file.exists():
        try:
            # Not splitlines(): names may contain other Unicode line separators.
            text = legacy_manifest_file.read_text(encoding="utf-8")
            return list(text.split("\n"))
        except (OSError, ValueError) as e:
            raise RuntimeError(
                f"Failed to read existing legacy manifest '{legacy_manifest_file}': {e}"
            ) from e
    return []


def _reject_locked_file(path: Path) -> None:
    """Refuse to replace a file the user protected with a filesystem flag."""
    flags = getattr(path.lstat(), "st_flags", 0)
    if flags & (stat.UF_IMMUTABLE | stat.UF_APPEND):
        raise RuntimeError(
            f"Album file '{path}' is locked, so it cannot be replaced. Unlock it "
            f"(Finder > Get Info > Locked, or 'chflags nouchg') and retry."
        )


def _unlock_copy(path: Path) -> None:
    """Drop lock flags copied from a protected source (macOS and BSD).

    Protected camera files arrive locked; a locked staged copy could neither be
    published by hard link, cleaned up, nor replaced by a later run.
    """
    flags = getattr(path.lstat(), "st_flags", 0)
    locks = flags & (stat.UF_IMMUTABLE | stat.UF_APPEND)
    if locks and hasattr(os, "chflags"):
        os.chflags(path, flags & ~locks)


def _read_previous_album(
    output_path: Path, *, overwrite: bool
) -> tuple[set[str], dict[Path, FileIdentity | None]]:
    """Validate an album directory before it is changed.

    Returns the tracked file names and the identities of every file the
    transaction may replace, including both reserved manifest paths.
    """
    resolved_output = output_path.resolve()
    identities: dict[Path, FileIdentity | None] = {}
    for name in (MANIFEST_FILENAME, LEGACY_MANIFEST_FILENAME):
        path = output_path / name
        if path.is_symlink():
            raise RuntimeError(
                f"Manifest file '{path}' is a symlink. Refusing to proceed."
            )
        identities[path] = file_identity(path)
        if identities[path] is not None:
            _reject_locked_file(path)

    if not overwrite and album_has_content(output_path):
        raise RuntimeError(
            f"Output directory '{output_path}' is not empty. "
            "Specify overwrite=True to allow writing to it."
        )

    tracked: set[str] = set()
    for fname in _read_manifest_entries(output_path):
        if not isinstance(fname, str):
            raise RuntimeError(
                f"Manifest security error: invalid non-string entry in manifest: {fname!r}"
            )
        if not fname:
            continue
        # Path traversal protection
        if Path(fname).name != fname or fname in (
            ".",
            "..",
            MANIFEST_FILENAME,
            LEGACY_MANIFEST_FILENAME,
        ):
            raise RuntimeError(
                f"Manifest security error: invalid or path-traversal entry '{fname}' in manifest."
            )
        target = output_path / fname
        try:
            if target.resolve().parent != resolved_output:
                raise RuntimeError("entry resolves outside output directory.")
            # Reject directories, symlinks, and special files before any change.
            identities[target] = file_identity(target)
            if identities[target] is not None:
                _reject_locked_file(target)
        except (OSError, RuntimeError, ValueError) as e:
            raise RuntimeError(
                f"Manifest security error validating '{fname}': {e}"
            ) from e
        tracked.add(fname)
    return tracked, identities


def _album_filename(output_path: Path, prefix: str, name: str) -> str:
    """Prefix *name*, shortening its stem if the filesystem rejects the length."""
    filename = prefix + name
    try:
        (output_path / filename).lstat()
    except OSError as e:
        if e.errno != errno.ENAMETOOLONG:
            return filename
        suffix = Path(name).suffix
        stem = prefix + name.removesuffix(suffix)
        while stem and len(os.fsencode(stem + suffix)) > _MAX_NAME_BYTES:
            stem = stem[:-1]
        return stem + suffix
    return filename


def _remove_temporary_directory(path: Path | None, names: Iterable[str]) -> None:
    """Remove a staging or backup directory that may hold files called *names*."""
    if path is None:
        return
    shutil.rmtree(path, ignore_errors=True)
    if path.exists() and not path.is_symlink():
        # macOS lists accented names on exFAT in decomposed form but deletes
        # them only by the form they were written in, so use the exact names.
        for name in names:
            with suppress(OSError):
                (path / name).unlink()
        shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        logger.warning("Could not remove temporary directory '%s'.", path)


def _copy_top_images_locked(
    images: list[ScoredImage],
    output_path: Path,
    *,
    overwrite: bool = False,
) -> int:
    """Copy the selected images to *output_path* with zero-padded index prefixes.

    Uses transactional staging and attempts rollback if commit fails:
    - All new images and manifest are staged in an isolated temporary directory.
    - Previous manifest and files to be replaced are safely backed up before committing.
    - Failed commits restore prior files where safe; uncertain ownership or
      concurrent replacements cause recovery backups to be retained.
    - JSON manifest avoids corruption from newlines or special characters in filenames.

    Returns the number of successfully copied images.
    Validation and handled transaction failures raise RuntimeError. Other
    filesystem errors can raise OSError; cancellation propagates after successful
    rollback. Cleanup is best effort, with uncertain recovery backups retained.
    """
    manifest_file = output_path / MANIFEST_FILENAME
    legacy_manifest_file = output_path / LEGACY_MANIFEST_FILENAME
    validated_previous_entries, previous_identities = _read_previous_album(
        output_path, overwrite=overwrite
    )
    tracked_identities = {
        previous_identities[output_path / name] for name in validated_previous_entries
    }

    if not images:
        return 0

    width = len(str(len(images)))
    new_manifest_entries: list[str] = []

    # Pre-validate all target destinations before copying anything
    for idx, scored in enumerate(images, start=1):
        filename = _album_filename(output_path, f"{idx:0{width}d}_", scored.path.name)
        dest = output_path / filename

        # Reject untracked destination collisions. Compare identities as well as
        # names: a case- or Unicode-insensitive filesystem can hold the tracked
        # file under a differently spelled name.
        if (
            (dest.exists() or dest.is_symlink())
            and filename not in validated_previous_entries
            and file_identity(dest) not in tracked_identities
        ):
            raise RuntimeError(
                f"Destination file '{dest}' already exists and is not tracked by the previous manifest. "
                "Refusing to overwrite untracked file."
            )
        new_manifest_entries.append(filename)

    # Allocate staging and backup directories under cleanup protection
    staging_dir: Path | None = None
    backup_dir: Path | None = None
    preserve_backup = False

    try:
        staging_dir = Path(tempfile.mkdtemp(dir=output_path, prefix=".curator_stage_"))
        backup_dir = Path(tempfile.mkdtemp(dir=output_path, prefix=".curator_backup_"))

        # Step 1: Copy all images into the staging directory
        for scored, filename in zip(
            tqdm(images, desc="Copying"), new_manifest_entries, strict=True
        ):
            staged_dest = staging_dir / filename
            try:
                shutil.copy2(scored.path, staged_dest)
                _unlock_copy(staged_dest)
            except OSError as e:
                raise RuntimeError(
                    f"Failed to copy '{scored.path}' to staging: {e}"
                ) from e

        # Step 2: Create staged JSON manifest
        staged_manifest = staging_dir / MANIFEST_FILENAME
        manifest_payload = {
            "version": 1,
            "files": new_manifest_entries,
        }
        manifest_bytes = json.dumps(manifest_payload, indent=2).encode("utf-8")
        try:
            fd = os.open(
                staged_manifest,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
            with open(fd, "wb", closefd=True) as mf:
                mf.write(manifest_bytes)
        except OSError as e:
            raise RuntimeError(
                f"Failed to write staging manifest '{staged_manifest}': {e}"
            ) from e

        # Step 3: Publish staged files, attempting rollback on commit failure.
        moved_to_backup: list[tuple[Path, Path]] = []
        committed_new_files: list[_Publication] = []
        manifest_backed_up = False
        legacy_manifest_backed_up = False

        # Keep recovery files unless commit or rollback explicitly completes.
        preserve_backup = True
        try:
            # 3A: Backup existing manifest files
            for path, identity in previous_identities.items():
                if file_identity(path) != identity:
                    raise RuntimeError(f"Tracked file '{path}' changed during staging.")
            if manifest_file.exists():
                manifest_backed_up = True
                os.replace(manifest_file, backup_dir / MANIFEST_FILENAME)
            if legacy_manifest_file.exists():
                legacy_manifest_backed_up = True
                os.replace(legacy_manifest_file, backup_dir / LEGACY_MANIFEST_FILENAME)

            # Backup previous tracked files (both obsolete ones and ones being replaced)
            for fname in sorted(validated_previous_entries):
                dest_file = output_path / fname
                if dest_file.exists() or dest_file.is_symlink():
                    bkp_file = backup_dir / fname
                    moved_to_backup.append((dest_file, bkp_file))
                    if file_identity(dest_file) != previous_identities[dest_file]:
                        raise RuntimeError(
                            f"Tracked file '{dest_file}' changed during commit."
                        )
                    os.replace(dest_file, bkp_file)

            # 3B: Publish each staged file without clobbering existing entries.
            for filename in new_manifest_entries:
                staged_src = staging_dir / filename
                final_dest = output_path / filename
                _publish_new_file(staged_src, final_dest, committed_new_files)

            # The manifest slot must still be vacant after backing up its old entry.
            _publish_new_file(staged_manifest, manifest_file, committed_new_files)

        except BaseException as e:
            # Rollback on ANY commit failure
            logger.error("Commit failed, rolling back changes: %s", e)
            rollback_errors: list[str] = []

            for publication in reversed(committed_new_files):
                try:
                    _remove_publication(publication)
                except (OSError, RuntimeError) as err:
                    rollback_errors.append(str(err))

            for orig_dest, bkp_file in reversed(moved_to_backup):
                try:
                    if bkp_file.exists() or bkp_file.is_symlink():
                        _restore_backup(bkp_file, orig_dest)
                except (OSError, RuntimeError) as err:
                    rollback_errors.append(
                        f"Failed to restore '{orig_dest}' from backup: {err}"
                    )

            if manifest_backed_up and (backup_dir / MANIFEST_FILENAME).exists():
                try:
                    _restore_backup(backup_dir / MANIFEST_FILENAME, manifest_file)
                except (OSError, RuntimeError) as err:
                    rollback_errors.append(
                        f"Failed to restore manifest '{manifest_file}': {err}"
                    )
            if (
                legacy_manifest_backed_up
                and (backup_dir / LEGACY_MANIFEST_FILENAME).exists()
            ):
                try:
                    _restore_backup(
                        backup_dir / LEGACY_MANIFEST_FILENAME,
                        legacy_manifest_file,
                    )
                except (OSError, RuntimeError) as err:
                    rollback_errors.append(f"Failed to restore legacy manifest: {err}")

            if rollback_errors:
                preserve_backup = True
                logger.critical(
                    "Rollback encountered errors. Backup files preserved at: %s",
                    backup_dir,
                )
                raise RuntimeError(
                    f"Commit failed ({e}) and rollback encountered errors. "
                    f"Recovery files preserved in '{backup_dir}': {'; '.join(rollback_errors)}"
                ) from e

            preserve_backup = False
            if not isinstance(e, Exception):
                raise
            raise RuntimeError(f"Commit phase failed and was rolled back: {e}") from e

        else:
            # Cancellation after the commit body must not begin rollback once
            # the recovery files have been marked disposable.
            preserve_backup = False

    finally:
        # Cleanup temporary staging and backup directories
        _remove_temporary_directory(staging_dir, new_manifest_entries)
        if not preserve_backup:
            _remove_temporary_directory(backup_dir, validated_previous_entries)

    logger.info("Copied %d images to %s", len(images), output_path)
    return len(images)
