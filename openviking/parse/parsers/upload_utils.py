# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Shared upload utilities for directory and file uploading to VikingFS."""

import asyncio
import codecs
import os
import re
from pathlib import Path
from typing import Any, List, Optional, Set, Tuple, Union

from openviking.parse.gitignore import GitignoreMatcher
from openviking.parse.parsers.constants import (
    ADDITIONAL_TEXT_EXTENSIONS,
    CODE_EXTENSIONS,
    DOCUMENTATION_EXTENSIONS,
    IGNORE_DIRS,
    IGNORE_EXTENSIONS,
    TEXT_ENCODINGS,
    UTF8_VARIANTS,
)
from openviking_cli.utils.logger import get_logger

logger = get_logger(__name__)


# Common text files that have no extension but should be treated as text.
_EXTENSIONLESS_TEXT_NAMES: Set[str] = {
    "LICENSE",
    "LICENCE",
    "MAKEFILE",
    "DOCKERFILE",
    "VAGRANTFILE",
    "GEMFILE",
    "RAKEFILE",
    "PROCFILE",
    "CODEOWNERS",
    "AUTHORS",
    "CONTRIBUTORS",
    "CHANGELOG",
    "CHANGES",
    "NEWS",
    "NOTICE",
    "TODO",
    "BUILD",
}


def is_text_file(file_path: Union[str, Path]) -> bool:
    """Return True when the file extension is treated as text content."""
    p = Path(file_path)
    extension = p.suffix.lower()
    if extension:
        return (
            extension in CODE_EXTENSIONS
            or extension in DOCUMENTATION_EXTENSIONS
            or extension in ADDITIONAL_TEXT_EXTENSIONS
        )
    # Extensionless files: check against known text file names (case-insensitive).
    return p.name.upper() in _EXTENSIONLESS_TEXT_NAMES


# Enough to tell text from a binary format without reading a large file whole.
_SNIFFED_BYTES = 8192
_UTF16_MARKS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
# Text too, but the summary would send the key to a model.
_PRIVATE_KEY_MARKS = (b"PRIVATE KEY-----", b"PuTTY-User-Key-File")


def has_text_content(file_path: Union[str, Path]) -> bool:
    """Return True when the file holds text, whatever its extension.

    For files that :func:`is_text_file` doesn't know: no list names every
    language, and one left out would be dropped without a word. Extensions known
    to be binary stay out, and so do private keys.
    """
    p = Path(file_path)
    if p.suffix.lower() in IGNORE_EXTENSIONS:
        return False
    try:
        with p.open("rb") as file:
            head = file.read(_SNIFFED_BYTES)
    except OSError:
        return False
    if any(mark in head for mark in _PRIVATE_KEY_MARKS):
        return False
    if head.startswith(_UTF16_MARKS):
        head = head.decode("utf-16", errors="ignore").encode()
    # An 8-bit text can hold any byte from 128 up, but hardly a control character.
    controls = sum(byte < 32 and byte not in b"\t\n\r\f\x1b" for byte in head)
    return bool(head) and b"\x00" not in head and controls / len(head) <= 0.05


def utf16_to_utf8(content: bytes) -> bytes:
    """Convert text that starts with a UTF-16 mark; leave anything else alone.

    VikingFS reads files back as 8-bit text. Other encodings are not guessed at,
    because a wrong guess would spoil the stored file.
    """
    if not content.startswith(_UTF16_MARKS):
        return content
    try:
        return content.decode("utf-16").encode("utf-8")
    except UnicodeDecodeError:
        return content


def detect_and_convert_encoding(content: bytes, file_path: Union[str, Path] = "") -> bytes:
    """Detect text encoding and normalize content to UTF-8 when needed."""
    if not is_text_file(file_path):
        return content

    try:
        # Check for potential binary content (null bytes in first 8KB)
        # Binary files often contain null bytes which can cause issues
        sample_size = min(8192, len(content))
        if b"\x00" in content[:sample_size]:
            null_count = content[:sample_size].count(b"\x00")
            # If more than 5% null bytes in sample, likely binary - don't process
            if null_count / sample_size > 0.05:
                logger.debug(
                    f"Detected binary content in {file_path} (null bytes: {null_count}), skipping encoding detection"
                )
                return content

        detected_encoding: Optional[str] = None
        for encoding in TEXT_ENCODINGS:
            try:
                decoded = content.decode(encoding)
                # Additional validation: check for control characters that suggest binary
                control_chars = sum(1 for c in decoded[:1000] if ord(c) < 32 and c not in "\t\n\r")
                if control_chars / min(1000, len(decoded)) > 0.05:  # More than 5% control chars
                    continue
                detected_encoding = encoding
                break
            except UnicodeDecodeError:
                continue

        if detected_encoding is None:
            logger.warning(f"Encoding detection failed for {file_path}: no matching encoding found")
            return content

        if detected_encoding not in UTF8_VARIANTS:
            decoded_content = content.decode(detected_encoding, errors="replace")
            # Remove null bytes from decoded content as they can cause issues downstream
            if "\x00" in decoded_content:
                decoded_content = decoded_content.replace("\x00", "")
                logger.debug(f"Removed null bytes from decoded content in {file_path}")
            content = decoded_content.encode("utf-8")
            logger.debug(f"Converted {file_path} from {detected_encoding} to UTF-8")

        return content
    except Exception as exc:
        logger.warning(f"Encoding detection failed for {file_path}: {exc}")
        return content


def should_skip_file(
    file_path: Path,
    max_file_size: int = 10 * 1024 * 1024,
    ignore_extensions: Optional[Set[str]] = None,
) -> Tuple[bool, str]:
    """Return whether to skip a file and the reason for skipping."""
    effective_ignore_extensions = (
        ignore_extensions if ignore_extensions is not None else IGNORE_EXTENSIONS
    )

    if file_path.name.startswith("."):
        return True, "hidden file"

    if file_path.is_symlink():
        return True, "symbolic link"

    extension = file_path.suffix.lower()
    if extension in effective_ignore_extensions:
        return True, f"ignored extension: {extension}"

    try:
        file_size = file_path.stat().st_size
        if file_size > max_file_size:
            return True, f"file too large: {file_size} bytes"
        if file_size == 0:
            return True, "empty file"
    except OSError as exc:
        return True, f"os error: {exc}"

    return False, ""


def should_skip_directory(
    dir_name: str,
    ignore_dirs: Optional[Set[str]] = None,
) -> bool:
    """Return True when a directory should be skipped during traversal."""
    effective_ignore_dirs = ignore_dirs if ignore_dirs is not None else IGNORE_DIRS
    return dir_name in effective_ignore_dirs or dir_name.startswith(".")


_UNSAFE_PATH_RE = re.compile(r"(^|[\\/])\.\.($|[\\/])")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _sanitize_rel_path(rel_path: str) -> str:
    """Normalize a relative path and reject unsafe components.

    Uses OS-independent checks so that Windows-style drive prefixes and
    backslash separators are rejected even when running on Linux/macOS.
    """
    if not rel_path:
        raise ValueError(f"Unsafe relative path rejected: {rel_path!r}")
    # Reject absolute paths (Unix or Windows style)
    if rel_path.startswith("/") or rel_path.startswith("\\"):
        raise ValueError(f"Unsafe relative path rejected: {rel_path}")
    # Reject Windows drive letters (C:\..., C:foo)
    if _DRIVE_RE.match(rel_path):
        raise ValueError(f"Unsafe relative path rejected: {rel_path}")
    # Reject parent-directory traversal (../ or ..\)
    if _UNSAFE_PATH_RE.search(rel_path):
        raise ValueError(f"Unsafe relative path rejected: {rel_path}")
    # Normalize to forward slashes
    return rel_path.replace("\\", "/")


async def upload_text_files(
    file_paths: List[Tuple[Path, str]],
    viking_uri_base: str,
    viking_fs: Any,
) -> Tuple[int, List[str]]:
    """Upload text files to VikingFS and return uploaded count with warnings."""
    uploaded_count = 0
    warnings: List[str] = []

    for file_path, rel_path in file_paths:
        try:
            safe_rel = _sanitize_rel_path(rel_path)
            target_uri = f"{viking_uri_base}/{safe_rel}"
            content = file_path.read_bytes()
            content = detect_and_convert_encoding(content, file_path)
            await viking_fs.write_file_bytes(target_uri, content)
            uploaded_count += 1
        except Exception as exc:
            warning = f"Failed to upload {file_path}: {exc}"
            warnings.append(warning)
            logger.warning(warning)

    return uploaded_count, warnings


_UPLOAD_CONCURRENCY = 8


async def upload_directory(
    local_dir: Path,
    viking_uri_base: str,
    viking_fs: Any,
    ignore_dirs: Optional[Set[str]] = None,
    ignore_extensions: Optional[Set[str]] = None,
    max_file_size: int = 10 * 1024 * 1024,
) -> Tuple[int, List[str]]:
    """Upload an entire directory recursively and return uploaded count with warnings.

    Optimized: collects all files in one pass, pre-creates directories upfront,
    then uploads all files concurrently (up to _UPLOAD_CONCURRENCY at a time).
    """
    effective_ignore_dirs = ignore_dirs if ignore_dirs is not None else IGNORE_DIRS
    effective_ignore_extensions = (
        ignore_extensions if ignore_extensions is not None else IGNORE_EXTENSIONS
    )
    gitignore_matcher = GitignoreMatcher(local_dir)

    warnings: List[str] = []

    # --- Phase 1: Collect files and unique parent directory URIs in one pass ---
    files_to_upload: List[Tuple[Path, str]] = []  # (local_path, target_uri)
    parent_uris: Set[str] = {viking_uri_base}

    for root, dirs, files in os.walk(local_dir):
        dir_path = Path(root)
        dir_spec = gitignore_matcher.spec_for_dir(dir_path)

        # Prune subdirectories in-place so os.walk won't descend into them
        kept = []
        for d in dirs:
            sub_dir_path = dir_path / d
            should_skip = should_skip_directory(d, ignore_dirs=effective_ignore_dirs)
            if should_skip:
                continue

            if gitignore_matcher.is_ignored_dir(sub_dir_path, dir_spec):
                continue

            kept.append(d)

        dirs[:] = kept

        for file_name in files:
            file_path = dir_path / file_name
            should_skip, _ = should_skip_file(
                file_path,
                max_file_size=max_file_size,
                ignore_extensions=effective_ignore_extensions,
            )
            if should_skip:
                continue

            if gitignore_matcher.is_ignored_file(file_path, dir_spec):
                continue

            rel_path_str = str(file_path.relative_to(local_dir)).replace(os.sep, "/")
            try:
                safe_rel = _sanitize_rel_path(rel_path_str)
            except ValueError as exc:
                warning = f"Skipping {file_path}: {exc}"
                warnings.append(warning)
                logger.warning(warning)
                continue
            target_uri = f"{viking_uri_base}/{safe_rel}"
            files_to_upload.append((file_path, target_uri))
            parent_uris.add(target_uri.rsplit("/", 1)[0])

    # --- Phase 2: Pre-create all directories ---
    # Memoized mkdir: each unique VikingFS path is created at most once.
    # This is equivalent to _ensure_parent_dirs but avoids redundant HTTP calls
    # by tracking already-processed paths across all directories.
    _created: Set[str] = set()

    for dir_uri in sorted(parent_uris):
        if dir_uri in _created:
            continue
        try:
            await viking_fs.mkdir(dir_uri, exist_ok=True)
            _created.add(dir_uri)
        except Exception as e:
            if "already" in str(e).lower():
                _created.add(dir_uri)
            else:
                logger.warning(f"Failed to create directory {dir_uri}: {e}")

    # --- Phase 3: Upload files concurrently ---
    sem = asyncio.Semaphore(_UPLOAD_CONCURRENCY)
    errors: List[Optional[str]] = [None] * len(files_to_upload)

    async def _upload_one(idx: int, file_path: Path, target_uri: str) -> None:
        async with sem:

            def _read_and_encode() -> bytes:
                content = file_path.read_bytes()
                return detect_and_convert_encoding(content, file_path)

            try:
                encoded = await asyncio.to_thread(_read_and_encode)
                await viking_fs.write_file_bytes(target_uri, encoded)
            except Exception as exc:
                errors[idx] = f"Failed to upload {file_path}: {exc}"

    await asyncio.gather(*[_upload_one(i, fp, uri) for i, (fp, uri) in enumerate(files_to_upload)])

    for err in errors:
        if err:
            warnings.append(err)
            logger.warning(err)

    uploaded_count = sum(1 for e in errors if e is None)
    return uploaded_count, warnings
