"""Filesystem and CLI behaviour on real-world volumes, names, and interruptions."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import signal
import stat
import unicodedata
from pathlib import Path
from unittest import mock

import pytest
import torch
from PIL import Image

from photo_curator.cli import main
from photo_curator.models import ScoredImage
from photo_curator.storage import copy_top_images, export_scores_csv
from tests.conftest import save_test_image

MANIFEST = ".curator_manifest.json"
NO_LINKS = OSError(errno.ENOTSUP, "hard links unsupported")
posix_permissions = pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions enforced for a non-root user",
)


def scored(path: Path, total: float = 0.9) -> ScoredImage:
    return ScoredImage(path, total, 0.5, 0.5, 0.0)


def photo(path: Path, color: tuple[int, int, int] = (128, 128, 128)) -> Path:
    save_test_image(path, color=color)
    return path


def snapshot(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in directory.iterdir()}


def same_file(first: Path, second: Path) -> bool:
    return second.exists() and first.samefile(second)


def run_cli(*argv: str, embeddings=None, similarities=None):
    """Run the real CLI with only CLIP inference replaced; return the model loader."""

    def aesthetic(images, *args, **kwargs):
        count = len(images)
        return (
            list(similarities or [0.5] * count),
            list(embeddings or [torch.tensor([float(i + 1), 1.0]) for i in range(count)]),
        )

    with (
        mock.patch("sys.argv", ["photo-curator", *argv]),
        mock.patch("photo_curator.cli.load_clip_model") as loader,
        mock.patch("photo_curator.cli.encode_reference_text"),
        mock.patch("photo_curator.cli.aesthetic_score_batch", side_effect=aesthetic),
    ):
        try:
            main()
        except SystemExit as exc:
            return exc.code, loader
    return 0, loader


@pytest.fixture
def album(tmp_path):
    """An album holding one photo, plus a different photo to replace it with."""
    old = photo(tmp_path / "src" / "old.jpg", (10, 20, 30))
    new = photo(tmp_path / "src" / "new.jpg", (200, 100, 50))
    out = tmp_path / "out"
    copy_top_images([scored(old)], out)
    return old, new, out


def fail_manifest_publication(real):
    def publish(source, destination, journal):
        if Path(destination).name == MANIFEST and ".curator_stage_" in str(source):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(source, destination, journal)

    return publish


# --- Volumes without hard links (exFAT, FAT32) ------------------------------


class _VolatileInode:
    """A stat result whose inode is a placeholder, as FAT reports for empty files."""

    st_ino = 2**64 - 3

    def __init__(self, info):
        self._info = info

    def __getattr__(self, name):
        return getattr(self._info, name)


def test_rollback_survives_inodes_that_change_on_first_write(album):
    """macOS numbers FAT files by first cluster, so an empty file's inode is not final."""
    from photo_curator import storage

    _, new, out = album
    before = snapshot(out)
    real_fstat, real_identity = os.fstat, storage.file_identity

    def fstat(fd):
        info = real_fstat(fd)
        return info if info.st_size else _VolatileInode(info)

    def identity(path):
        found = real_identity(path)
        if found is not None and not path.stat().st_size:
            return found[0], _VolatileInode.st_ino
        return found

    with (
        mock.patch("photo_curator.storage.os.link", side_effect=NO_LINKS),
        mock.patch("photo_curator.storage.os.fstat", side_effect=fstat),
        mock.patch("photo_curator.storage.file_identity", side_effect=identity),
        mock.patch(
            "photo_curator.storage._publish_new_file",
            side_effect=fail_manifest_publication(storage._publish_new_file),
        ),
        pytest.raises(RuntimeError, match="was rolled back"),
    ):
        copy_top_images([scored(new)], out, overwrite=True)
    assert snapshot(out) == before


def test_album_without_hard_links_is_published_and_restored_without_second_copy(album):
    """A nearly full card must not need room to stream every file a second time."""
    from photo_curator import storage

    old, new, out = album
    before = snapshot(out)
    disk_full = OSError(errno.ENOSPC, "No space left on device")
    with (
        mock.patch("photo_curator.storage.os.link", side_effect=NO_LINKS),
        mock.patch("shutil.copyfileobj", side_effect=disk_full),
    ):
        with (
            mock.patch(
                "photo_curator.storage._publish_new_file",
                side_effect=fail_manifest_publication(storage._publish_new_file),
            ),
            pytest.raises(RuntimeError, match="was rolled back"),
        ):
            copy_top_images([scored(new)], out, overwrite=True)
        assert snapshot(out) == before
        assert copy_top_images([scored(new)], out, overwrite=True) == 1
    assert (out / "1_new.jpg").read_bytes() == new.read_bytes()
    assert sorted(snapshot(out)) == [MANIFEST, "1_new.jpg"]


@pytest.mark.parametrize("moment", ["before", "after"])
def test_interrupted_restore_without_hard_links_never_loses_the_photo(album, moment):
    """Once a backup is renamed into place, cleanup must not delete the only copy."""
    from photo_curator import storage

    old, new, out = album
    real_replace = os.replace

    def replace(src, dst):
        if ".curator_backup_" in str(src) and Path(dst).name == "1_old.jpg":
            if moment == "after":
                real_replace(src, dst)
            raise KeyboardInterrupt
        return real_replace(src, dst)

    with (
        mock.patch("photo_curator.storage.os.link", side_effect=NO_LINKS),
        mock.patch("photo_curator.storage.os.replace", side_effect=replace),
        mock.patch(
            "photo_curator.storage._publish_new_file",
            side_effect=fail_manifest_publication(storage._publish_new_file),
        ),
        pytest.raises(KeyboardInterrupt),
    ):
        copy_top_images([scored(new)], out, overwrite=True)
    survivors = [p for p in out.rglob("1_old.jpg") if p.read_bytes() == old.read_bytes()]
    assert len(survivors) == 1


@pytest.mark.parametrize("hard_links", [True, False])
def test_rollback_never_deletes_a_file_another_program_put_in_place(
    album, tmp_path, hard_links
):
    from photo_curator import storage

    old, new, out = album
    real_publish = storage._publish_new_file

    def publish(source, destination, journal):
        if Path(destination).name == MANIFEST and ".curator_stage_" in str(source):
            (tmp_path / "theirs").write_text("someone else's photo")
            os.replace(tmp_path / "theirs", out / "1_new.jpg")
            raise OSError(errno.EIO, "I/O error")
        return real_publish(source, destination, journal)

    link = os.link if hard_links else mock.Mock(side_effect=NO_LINKS)
    with (
        mock.patch("photo_curator.storage.os.link", link),
        mock.patch("photo_curator.storage._publish_new_file", side_effect=publish),
        pytest.raises(RuntimeError, match="Recovery files preserved"),
    ):
        copy_top_images([scored(new)], out, overwrite=True)
    assert (out / "1_new.jpg").read_text() == "someone else's photo"
    assert (out / "1_old.jpg").read_bytes() == old.read_bytes()


@pytest.mark.parametrize("reused", ["reservation", "photo"])
def test_rollback_keeps_another_programs_file_that_reuses_our_inode(album, reused):
    """Linux hands a freed inode number to the next new file, so it proves nothing."""
    from photo_curator import storage

    old, new, out = album
    target = out / "1_new.jpg"
    real_publish, real_replace = storage._publish_new_file, os.replace
    real_identity = storage.file_identity
    freed = {}
    swapped = False

    def replace(src, dst):
        if Path(dst).name == target.name:
            freed["reservation"] = real_identity(target)
        real_replace(src, dst)
        if Path(dst).name == target.name:
            freed["photo"] = real_identity(target)

    def publish(source, destination, journal):
        nonlocal swapped
        if Path(destination).name == MANIFEST and ".curator_stage_" in str(source):
            target.unlink()
            target.write_text("someone else's photo")
            swapped = True
            raise OSError(errno.EIO, "I/O error")
        return real_publish(source, destination, journal)

    def identity(path):
        reuses = swapped and Path(path).name == target.name and target.exists()
        return freed[reused] if reuses else real_identity(path)

    with (
        mock.patch("photo_curator.storage.os.link", side_effect=NO_LINKS),
        mock.patch("photo_curator.storage.os.replace", side_effect=replace),
        mock.patch("photo_curator.storage.file_identity", side_effect=identity),
        mock.patch("photo_curator.storage._publish_new_file", side_effect=publish),
        pytest.raises(RuntimeError, match="Recovery files preserved"),
    ):
        copy_top_images([scored(new)], out, overwrite=True)
    assert target.read_text() == "someone else's photo"
    assert (out / "1_old.jpg").read_bytes() == old.read_bytes()


def test_interrupted_reservation_is_cleaned_up_completely(album):
    """Ctrl-C right after a name is reserved leaves an empty file that is safe to remove."""
    _, new, out = album
    before = snapshot(out)
    real_open = os.open

    def interrupt(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        if Path(path).name == "1_new.jpg":
            os.close(fd)
            raise KeyboardInterrupt
        return fd

    with (
        mock.patch("photo_curator.storage.os.link", side_effect=NO_LINKS),
        mock.patch("photo_curator.storage.os.open", side_effect=interrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        copy_top_images([scored(new)], out, overwrite=True)
    assert snapshot(out) == before


def test_file_written_into_a_reserved_name_is_kept(album):
    """Another program can win the moment between reserving a name and renaming."""
    old, new, out = album
    real_open = os.open

    def open_then_lose_race(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if Path(path).name == "1_new.jpg":
            os.write(fd, b"someone else's photo")
        return fd

    with (
        mock.patch("photo_curator.storage.os.link", side_effect=NO_LINKS),
        mock.patch("photo_curator.storage.os.open", side_effect=open_then_lose_race),
        pytest.raises(RuntimeError, match="Recovery files preserved"),
    ):
        copy_top_images([scored(new)], out, overwrite=True)
    assert (out / "1_new.jpg").read_bytes() == b"someone else's photo"
    assert (out / "1_old.jpg").read_bytes() == old.read_bytes()


def rmtree_on_macos_exfat(path, ignore_errors=False):
    """macOS lists accented names on exFAT in a form that it then cannot delete."""
    for entry in Path(path).iterdir():
        if entry.name.isascii():
            entry.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        os.rmdir(path)


@pytest.mark.parametrize("copy_fails", [False, True], ids=["backup", "staging"])
def test_accented_names_leave_no_temporary_folder_on_exfat(tmp_path, copy_fails):
    cafe = unicodedata.normalize("NFC", "caf\u00e9.jpg")
    old = photo(tmp_path / "old" / cafe)
    new = [photo(tmp_path / "new" / name, (1, 2, 3)) for name in (cafe, "b.jpg")]
    out = tmp_path / "out"
    copy_top_images([scored(old)], out)
    before = snapshot(out)
    real_copy = shutil.copy2

    def copy(src, dst):
        if copy_fails and Path(src).name == "b.jpg":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_copy(src, dst)

    expected = pytest.raises(RuntimeError, match="Failed to copy")
    with (
        mock.patch("photo_curator.storage.shutil.rmtree", side_effect=rmtree_on_macos_exfat),
        mock.patch("photo_curator.storage.shutil.copy2", side_effect=copy),
        expected if copy_fails else contextlib.nullcontext(),
    ):
        copy_top_images([scored(p) for p in new], out, overwrite=True)
    assert [p.name for p in out.iterdir() if p.is_dir()] == []
    if copy_fails:
        assert snapshot(out) == before
    else:
        assert (out / f"1_{cafe}").read_bytes() == new[0].read_bytes()


@pytest.mark.skipif(os.name == "nt", reason="creating symlinks needs privileges")
def test_cleanup_never_deletes_through_a_symlink(tmp_path):
    from photo_curator.storage import _remove_temporary_directory

    kept = photo(tmp_path / "elsewhere" / "1_a.jpg")
    link = tmp_path / ".curator_backup_x"
    link.symlink_to(kept.parent, target_is_directory=True)
    _remove_temporary_directory(link, ["1_a.jpg"])
    assert kept.exists()


# --- Locked (immutable) photos ----------------------------------------------


@pytest.fixture
def lock_file():
    """Set the macOS/BSD 'Locked' flag, clearing it again on teardown."""
    if not hasattr(os, "chflags"):
        pytest.skip("no file flags on this platform")
    locked: list[Path] = []

    def lock(path: Path) -> Path:
        try:
            os.chflags(path, stat.UF_IMMUTABLE)
        except OSError as exc:
            pytest.skip(f"file flags unavailable: {exc}")
        locked.append(path)
        return path

    yield lock
    for path in locked:
        if path.exists():
            os.chflags(path, 0)


def test_locked_source_photo_can_be_curated_repeatedly(tmp_path, lock_file):
    source = lock_file(photo(tmp_path / "src" / "a.jpg"))
    out = tmp_path / "out"
    copy_top_images([scored(source)], out)
    copy_top_images([scored(source)], out, overwrite=True)
    assert sorted(snapshot(out)) == [MANIFEST, "1_a.jpg"]
    assert source.stat().st_flags & stat.UF_IMMUTABLE


def test_locked_album_photo_is_reported_before_anything_is_staged(album, lock_file):
    """The user locked this copy, so say so rather than unlocking or half-replacing it."""
    _, new, out = album
    before = snapshot(out)
    lock_file(out / "1_old.jpg")
    with pytest.raises(RuntimeError, match="is locked"):
        copy_top_images([scored(new)], out, overwrite=True)
    assert snapshot(out) == before


def test_leftover_staging_directory_is_reported(tmp_path, caplog):
    source = photo(tmp_path / "a.jpg")
    with mock.patch("photo_curator.storage.shutil.rmtree"):
        copy_top_images([scored(source)], tmp_path / "out")
    assert "Could not remove temporary directory" in caplog.text


# --- Album lock placement ---------------------------------------------------


@posix_permissions
def test_album_inside_unwritable_parent(tmp_path):
    """The top level of an external drive is writable while /Volumes is not."""
    source = photo(tmp_path / "a.jpg")
    parent = tmp_path / "volumes"
    drive = parent / "USB"
    drive.mkdir(parents=True)
    parent.chmod(0o555)
    try:
        assert copy_top_images([scored(source)], drive) == 1
        assert sorted(snapshot(drive)) == [MANIFEST, "1_a.jpg"]
        (drive / ".curator.lock").mkdir()
        with pytest.raises(RuntimeError, match="locked by another writer"):
            copy_top_images([scored(source)], drive, overwrite=True)
    finally:
        parent.chmod(0o755)


def test_lock_inside_album_also_blocks_writers_that_can_lock_beside_it(album):
    _, new, out = album
    inner = out / ".curator.lock"
    inner.mkdir()
    with pytest.raises(RuntimeError, match="locked by another writer"):
        copy_top_images([scored(new)], out, overwrite=True)
    assert inner.is_dir()
    assert not (out.parent / ".out.curator.lock").exists()


# --- Names ------------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="Windows path limits differ")
def test_name_too_long_after_index_prefix_is_shortened(tmp_path):
    source = photo(tmp_path / ("a" * 251 + ".jpg"))
    out = tmp_path / "out"
    copy_top_images([scored(source)], out)
    (name,) = json.loads((out / MANIFEST).read_text())["files"]
    assert name.startswith("1_aaa") and name.endswith("a.jpg")
    assert (out / name).read_bytes() == source.read_bytes()


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("IMG.JPG", "IMG.jpg"),
        (unicodedata.normalize("NFC", "café.jpg"), unicodedata.normalize("NFD", "café.jpg")),
    ],
    ids=["case", "unicode"],
)
def test_overwrite_recognises_tracked_photo_under_equivalent_name(tmp_path, first, second):
    old, new = photo(tmp_path / "a" / first), photo(tmp_path / "b" / second, (1, 2, 3))
    if not same_file(old, old.with_name(second)):
        pytest.skip("filesystem treats these names as different files")
    out = tmp_path / "out"
    copy_top_images([scored(old)], out)
    copy_top_images([scored(new)], out, overwrite=True)
    (name,) = json.loads((out / MANIFEST).read_text())["files"]
    assert (out / name).read_bytes() == new.read_bytes()
    assert len(snapshot(out)) == 2


# --- Manifests and reports --------------------------------------------------


@pytest.mark.parametrize(
    ("name", "content"),
    [
        (".curator_manifest.txt", b"1_\xff\xfe.jpg\n"),
        (MANIFEST, b'{"files": ["1_a\\u0000.jpg"]}'),
        (MANIFEST, json.dumps({"files": ["a" * 4000]}).encode()),
    ],
    ids=["legacy-not-utf8", "nul", "too-long"],
)
def test_malformed_manifest_is_reported_as_runtime_error(tmp_path, name, content):
    out = tmp_path / "out"
    out.mkdir()
    (out / name).write_bytes(content)
    with pytest.raises(RuntimeError, match="[Mm]anifest"):
        copy_top_images([scored(photo(tmp_path / "a.jpg"))], out, overwrite=True)
    assert snapshot(out) == {name: content}


def test_legacy_manifest_splits_only_on_newlines(tmp_path):
    """Unicode line separators inside a name must not turn a user's file into a tracked one."""
    out = tmp_path / "out"
    out.mkdir()
    (out / ".curator_manifest.txt").write_text("1_x\u2028mine.jpg\n", encoding="utf-8")
    (out / "mine.jpg").write_text("untracked")
    copy_top_images([scored(photo(tmp_path / "a.jpg"))], out, overwrite=True)
    assert (out / "mine.jpg").read_text() == "untracked"


def test_csv_escapes_file_names_that_are_not_valid_unicode(tmp_path):
    report = tmp_path / "scores.csv"
    export_scores_csv([scored(Path("bad_\udcff.jpg"))], report)
    assert "bad_\\udcff.jpg" in report.read_text(encoding="utf-8")


# --- Output directory contents ----------------------------------------------


def test_operating_system_metadata_does_not_make_output_nonempty(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / ".DS_Store").write_bytes(b"finder")
    (out / "._.DS_Store").write_bytes(b"sidecar")
    (out / ".Trashes").mkdir()
    code, _ = run_cli(
        "--input", str(photo(tmp_path / "in" / "a.jpg").parent),
        "--output", str(out), "--no_deepface",
    )
    assert code == 0
    assert (out / "1_a.jpg").exists()
    assert (out / ".DS_Store").read_bytes() == b"finder"


# --- CLI: input/output overlap ----------------------------------------------


@pytest.fixture
def case_insensitive(tmp_path):
    probe = tmp_path / "Probe"
    probe.mkdir()
    if not (tmp_path / "probe").exists():
        pytest.skip("case-sensitive filesystem")


@pytest.mark.parametrize("subdirectory", ["", "2024"])
def test_output_guard_ignores_letter_case(tmp_path, case_insensitive, capsys, subdirectory):
    source = photo(tmp_path / "Photos" / subdirectory / "a.jpg")
    code, _ = run_cli(
        "--input", str(source.parent), "--output", str(tmp_path / "photos"),
        "--overwrite", "--no_deepface",
    )
    assert code == 2
    assert "cannot be the input directory or an ancestor" in capsys.readouterr().err
    assert [p.name for p in source.parent.iterdir()] == ["a.jpg"]


def test_nested_output_is_excluded_whatever_its_letter_case(tmp_path, case_insensitive):
    photo(tmp_path / "Photos" / "a.jpg")
    photo(tmp_path / "Photos" / "Album" / "mine.jpg")
    report = tmp_path / "scores.csv"
    code, _ = run_cli(
        "--input", str(tmp_path / "Photos"), "--output", str(tmp_path / "photos" / "album"),
        "--preview_csv", str(report), "--dryrun", "--no_deepface",
    )
    assert code == 0
    assert "a.jpg" in report.read_text()
    assert "mine.jpg" not in report.read_text()


# --- CLI: discovery ---------------------------------------------------------


def test_appledouble_sidecars_are_not_treated_as_photos(tmp_path, caplog):
    source = photo(tmp_path / "in" / "a.jpg")
    source.with_name("._a.jpg").write_bytes(b"\x00\x05\x16\x07")
    code, _ = run_cli(
        "--input", str(source.parent), "--output", str(tmp_path / "out"),
        "--dryrun", "--no_deepface",
    )
    assert code == 0
    assert "Could not read image" not in caplog.text


@posix_permissions
@pytest.mark.parametrize("mode", [0o444, 0o000])
def test_unreadable_subdirectory_is_skipped_with_a_warning(tmp_path, caplog, mode):
    photo(tmp_path / "in" / "a.jpg")
    private = photo(tmp_path / "in" / "private" / "b.jpg").parent
    private.chmod(mode)
    try:
        code, _ = run_cli(
            "--input", str(tmp_path / "in"), "--output", str(tmp_path / "out"), "--no_deepface",
        )
    finally:
        private.chmod(0o755)
    assert code == 0
    assert (tmp_path / "out" / "1_a.jpg").exists()
    assert "private" in caplog.text


@posix_permissions
def test_uncheckable_link_does_not_hide_the_rest_of_its_folder(tmp_path, caplog):
    folder = tmp_path / "in" / "trip"
    for name in ("a.jpg", "c.jpg", "day2/d.jpg"):
        photo(folder / name)
    private = photo(tmp_path / "private" / "b.jpg").parent
    (folder / "b.jpg").symlink_to(private / "b.jpg")
    private.chmod(0o000)
    try:
        assert pick(tmp_path) == ["1_a.jpg", "2_c.jpg", "3_d.jpg"]
    finally:
        private.chmod(0o755)


# --- CLI: fail early, keep results ------------------------------------------


@posix_permissions
def test_unwritable_album_is_rejected_before_scoring(tmp_path):
    source = photo(tmp_path / "in" / "a.jpg")
    out = tmp_path / "out"
    out.mkdir()
    out.chmod(0o555)
    try:
        code, loader = run_cli(
            "--input", str(source.parent), "--output", str(out), "--no_deepface",
        )
    finally:
        out.chmod(0o755)
    assert code == 1
    loader.assert_not_called()


@pytest.mark.parametrize("problem", ["lock", "manifest"])
def test_unusable_album_is_rejected_before_scoring(tmp_path, problem):
    source = photo(tmp_path / "in" / "a.jpg")
    out = tmp_path / "out"
    copy_top_images([scored(source)], out)
    if problem == "lock":
        (tmp_path / ".out.curator.lock").mkdir()
    else:
        (out / MANIFEST).write_text("not json")
    code, loader = run_cli(
        "--input", str(source.parent), "--output", str(out), "--overwrite", "--no_deepface",
    )
    assert code == 1
    loader.assert_not_called()


def test_scores_are_still_reported_when_copying_fails(tmp_path):
    source = photo(tmp_path / "in" / "a.jpg")
    report = tmp_path / "scores.csv"
    with mock.patch(
        "photo_curator.cli.copy_top_images", side_effect=PermissionError("read-only disk")
    ):
        code, _ = run_cli(
            "--input", str(source.parent), "--output", str(tmp_path / "out"),
            "--preview_csv", str(report), "--no_deepface",
        )
    assert code == 1
    assert "a.jpg" in report.read_text()


@pytest.mark.parametrize(
    "report",
    ["x/album", "x", "x/Album", "X"],
    ids=["output", "parent-of-output", "output-other-case", "parent-other-case"],
)
def test_report_in_place_of_a_new_output_directory_is_rejected(tmp_path, capsys, report):
    """The output does not exist yet, so it cannot be recognised as a directory."""
    source = photo(tmp_path / "in" / "a.jpg")
    code, loader = run_cli(
        "--input", str(source.parent), "--output", str(tmp_path / "x" / "album"),
        "--preview_csv", str(tmp_path / report), "--no_deepface",
    )
    assert code == 2
    assert "conflicts with the output directory" in capsys.readouterr().err
    loader.assert_not_called()
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize(
    "report",
    ["album/.curator.lock", ".album.curator.lock", "album/.curator.lock/scores.csv"],
    ids=["inside", "beside", "below"],
)
def test_report_cannot_take_the_place_of_an_album_lock(tmp_path, capsys, report):
    """A report left at a lock path would block every later run."""
    source = photo(tmp_path / "in" / "a.jpg")
    code, loader = run_cli(
        "--input", str(source.parent), "--output", str(tmp_path / "album"),
        "--preview_csv", str(tmp_path / report), "--no_deepface",
    )
    assert code == 2
    assert "conflicts with the album lock" in capsys.readouterr().err
    loader.assert_not_called()


def test_report_below_a_file_is_rejected_when_the_system_only_says_not_found(tmp_path):
    """Windows reports a path below a file as missing, not as 'not a directory'."""
    source = photo(tmp_path / "in" / "a.jpg")
    (tmp_path / "file.txt").write_text("not a directory")
    with mock.patch("photo_curator.cli.file_identity", return_value=None):
        code, loader = run_cli(
            "--input", str(source.parent), "--output", str(tmp_path / "out"), "--no_deepface",
            "--preview_csv", str(tmp_path / "file.txt" / "scores.csv"),
        )
    assert code == 2
    loader.assert_not_called()


@posix_permissions
@pytest.mark.parametrize("option", ["--input", "--output", "--preview_csv"])
def test_path_in_a_private_folder_gives_a_usage_error(tmp_path, capsys, option):
    source = photo(tmp_path / "in" / "a.jpg")
    private = tmp_path / "private"
    (private / "x").mkdir(parents=True)
    private.chmod(0o000)
    paths = {"--input": source.parent, "--output": tmp_path / "out", option: private / "x"}
    try:
        code, loader = run_cli(
            "--no_deepface", *(str(part) for pair in paths.items() for part in pair)
        )
    finally:
        private.chmod(0o755)
    assert code == 2
    assert f"error: {option}" in capsys.readouterr().err.replace("Input path", "--input")
    loader.assert_not_called()


@posix_permissions
def test_unlistable_output_gives_a_usage_error(tmp_path, capsys):
    source = photo(tmp_path / "in" / "a.jpg")
    out = tmp_path / "out"
    out.mkdir()
    out.chmod(0o311)
    try:
        code, _ = run_cli("--input", str(source.parent), "--output", str(out), "--no_deepface")
    finally:
        out.chmod(0o755)
    assert code == 2
    assert "error: --output" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="Windows path limits differ")
@pytest.mark.parametrize("option", ["--input", "--output", "--preview_csv"])
def test_overlong_path_gives_a_usage_error(tmp_path, option):
    source = photo(tmp_path / "in" / "a.jpg")
    paths = {"--input": source.parent, "--output": tmp_path / "out", option: tmp_path / ("n" * 300)}
    code, loader = run_cli(
        "--no_deepface", *(str(part) for pair in paths.items() for part in pair)
    )
    assert code == 2
    loader.assert_not_called()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--output", "{tmp}/file.txt/album"],
        ["--output", "{tmp}/loop"],
        ["--output", "{tmp}/out", "--preview_csv", "{tmp}/file.txt/scores.csv"],
        ["--output", "{tmp}/out", "--preview_csv", "{tmp}/loop/scores.csv"],
    ],
    ids=["output-below-file", "output-symlink-loop", "csv-below-file", "csv-in-symlink-loop"],
)
def test_impossible_paths_give_a_usage_error(tmp_path, capsys, arguments):
    source = photo(tmp_path / "in" / "a.jpg")
    (tmp_path / "file.txt").write_text("not a directory")
    try:
        (tmp_path / "loop").symlink_to(tmp_path / "loop")
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    code, loader = run_cli(
        "--input", str(source.parent), "--no_deepface",
        *(a.format(tmp=tmp_path) for a in arguments),
    )
    assert code == 2
    assert "error: --" in capsys.readouterr().err
    loader.assert_not_called()


@posix_permissions
def test_output_that_cannot_be_created_is_rejected_before_scoring(tmp_path):
    source = photo(tmp_path / "in" / "a.jpg")
    parent = tmp_path / "readonly"
    parent.mkdir()
    parent.chmod(0o555)
    try:
        code, loader = run_cli(
            "--input", str(source.parent), "--output", str(parent / "album"), "--no_deepface",
        )
    finally:
        parent.chmod(0o755)
    assert code == 1
    loader.assert_not_called()


@pytest.mark.parametrize("reason", ["bad-csv", "no-photos", "locked", "no-backend"])
def test_rejected_run_does_not_create_output(tmp_path, reason):
    source = tmp_path / "in"
    source.mkdir()
    extra = []
    if reason == "bad-csv":
        photo(source / "a.jpg")
        extra = ["--preview_csv", str(source), "--no_deepface"]
    elif reason == "locked":
        photo(source / "a.jpg")
        (tmp_path / ".out.curator.lock").mkdir()
    elif reason == "no-backend":
        photo(source / "a.jpg")
        extra = ["--weight_technical", "0", "--weight_aesthetic", "0"]
    with (
        mock.patch("photo_curator.cli.DEEPFACE_AVAILABLE", True),
        mock.patch("photo_curator.cli.get_deepface", return_value=None),
    ):
        code, _ = run_cli("--input", str(source), "--output", str(tmp_path / "out"), *extra)
    assert code
    assert not (tmp_path / "out").exists()


def test_deepface_is_not_loaded_for_invalid_arguments(tmp_path):
    source = photo(tmp_path / "in" / "a.jpg")
    with (
        mock.patch("photo_curator.cli.DEEPFACE_AVAILABLE", True),
        mock.patch("photo_curator.cli.get_deepface") as backend,
    ):
        code, _ = run_cli(
            "--input", str(source.parent), "--output", str(tmp_path / "out"),
            "--dedup_threshold", "7",
        )
    assert code == 2
    backend.assert_not_called()


def test_model_loading_failure_is_reported_without_traceback(tmp_path, caplog):
    source = photo(tmp_path / "in" / "a.jpg")
    argv = ["photo-curator", "--input", str(source.parent), "--output", str(tmp_path / "out"),
            "--no_deepface"]
    with (
        mock.patch("sys.argv", argv),
        mock.patch("photo_curator.cli.load_clip_model", side_effect=OSError("offline")),
        pytest.raises(SystemExit) as exc,
    ):
        main()
    assert exc.value.code == 1
    assert "Could not load the CLIP model: offline" in caplog.text


# --- CLI: termination signals -----------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_termination_signal_rolls_back_the_album(tmp_path, name):
    number = getattr(signal, name)
    old = photo(tmp_path / "old.jpg", (9, 9, 9))
    out = tmp_path / "out"
    copy_top_images([scored(old)], out)
    before = snapshot(out)
    source = photo(tmp_path / "in" / "new.jpg")
    real_link = os.link
    previous = signal.getsignal(number)

    def link(src, dst):
        real_link(src, dst)
        if Path(dst).name == "1_new.jpg":
            # Never let a missing handler kill the test process itself.
            assert signal.getsignal(number) is not signal.SIG_DFL, "signal not handled"
            signal.raise_signal(number)

    with mock.patch("photo_curator.storage.os.link", side_effect=link):
        code, _ = run_cli(
            "--input", str(source.parent), "--output", str(out), "--overwrite", "--no_deepface",
        )
    assert code == 128 + number
    assert snapshot(out) == before
    assert not (tmp_path / ".out.curator.lock").exists()
    assert signal.getsignal(number) is previous


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_later_termination_signal_still_works_if_the_first_was_lost(tmp_path):
    """Python drops exceptions raised inside __del__, so one signal may go unnoticed."""
    from photo_curator import cli

    now = [100.0]
    with (
        mock.patch("photo_curator.cli.time.monotonic", side_effect=lambda: now[0]),
        cli._exit_on_termination(),
    ):
        assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
        with pytest.raises(SystemExit):
            signal.raise_signal(signal.SIGTERM)
        signal.raise_signal(signal.SIGTERM)  # A repeat must not interrupt the rollback.
        now[0] += 60
        with pytest.raises(SystemExit):
            signal.raise_signal(signal.SIGTERM)


# --- CLI: choosing photos ---------------------------------------------------


def pick(tmp_path, *extra, **clip) -> list[str]:
    out = tmp_path / "out"
    code, _ = run_cli(
        "--input", str(tmp_path / "in"), "--output", str(out), "--no_deepface", *extra, **clip
    )
    assert code == 0
    return json.loads((out / MANIFEST).read_text())["files"]


@pytest.fixture
def sharp_and_flat(tmp_path):
    """'flat' has no detail; 'sharp' is full of it, so it wins on technical quality."""
    from tests.conftest import make_noisy_image

    photo(tmp_path / "in" / "flat.png")
    Image.fromarray(make_noisy_image(1024, 1024)).save(tmp_path / "in" / "sharp.png")


def test_best_scoring_photos_are_selected_first(tmp_path, sharp_and_flat):
    assert pick(tmp_path) == ["1_sharp.png", "2_flat.png"]


@pytest.mark.parametrize(
    ("weights", "winner"),
    [
        ([], "sharp"),
        (["--weight_technical", "0"], "flat"),
        (["--weight_aesthetic", "40"], "flat"),
    ],
    ids=["default", "no-technical", "mostly-aesthetic"],
)
def test_weights_decide_the_ranking(tmp_path, sharp_and_flat, weights, winner):
    # Discovery order is flat, sharp: CLIP slightly prefers flat, while the
    # technical score clearly prefers sharp.
    picked = pick(tmp_path, *weights, "--target", "1", similarities=[0.6, 0.5])
    assert picked == [f"1_{winner}.png"]


def test_dedup_threshold_suppresses_and_labels_duplicates(tmp_path, sharp_and_flat):
    report = tmp_path / "scores.csv"
    same = [torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0])]
    assert pick(
        tmp_path, "--dedup_threshold", "0.9", "--preview_csv", str(report), embeddings=same
    ) == ["1_sharp.png"]
    labels = {Path(r.split(",")[0]).name: r.split(",")[-1] for r in report.read_text().split()}
    assert labels["sharp.png"] == "Selected"
    assert labels["flat.png"] == "Duplicate_Suppressed"


def test_no_deepface_flag_keeps_an_available_backend_unused(tmp_path):
    source = photo(tmp_path / "in" / "a.jpg")
    with (
        mock.patch("photo_curator.cli.DEEPFACE_AVAILABLE", True),
        mock.patch("photo_curator.cli.get_deepface") as backend,
        mock.patch("photo_curator.cli.emotion_score", return_value=0.0) as emotion,
    ):
        run_cli("--input", str(source.parent), "--output", str(tmp_path / "out"), "--no_deepface")
    backend.assert_not_called()
    assert emotion.call_args.kwargs == {"deepface_enabled": False}
