"""Persistent JAX compilation cache shared by the FK and IK entry points.

JAX JIT-compiles per process: every ``jax.jit`` graph is lowered and compiled
by XLA the first time it runs, and by default the resulting executable lives
only in memory. That makes the IK solver pay the full XLA compile (~tens of
seconds on CPU) on every boot even though nothing changed between sessions.

Pointing ``jax_compilation_cache_dir`` at a stable on-disk location lets XLA
reuse compiled executables across processes. The cache key covers the computed
graph, jax/jaxlib versions, backend, and compile flags, so stale entries are
never reused — a jax upgrade or a change to the solver costs simply recompiles
and rewrites the cache. Note the cache only skips the XLA backend compile;
Python-side tracing and lowering (e.g. ``jaxls`` problem analysis) still runs
each session.

JAX writes an entry in place and never rewrites one that exists, so an entry a
power cut left empty or cut short would fail to load, and be recompiled, on
every later start. :func:`prune_damaged_entries` removes those.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

_logger = logging.getLogger(__name__)

# Which setups `axol ik.warm` has compiled (see teleop.warm). It vouches for
# the entries beside it, so it goes whenever a damaged one is removed.
WARMED_FILE = "warmed.json"

# An entry this young may still be being written by another process.
_SETTLED_S = 30.0
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def cache_dir() -> Path:
    """Where the compiled programs live, unless JAX was pointed elsewhere."""
    return Path.home() / ".almond" / "jax-cache"


def _damaged(path: Path) -> bool:
    data = path.read_bytes()
    if not data:
        return True
    if not data.startswith(_ZSTD_MAGIC):
        return False  # Another compressor (no zstandard): only judge by size.
    try:
        import zstandard
    except ImportError:
        return False
    try:
        zstandard.ZstdDecompressor().decompress(data)
    except zstandard.ZstdError:
        return True
    return False


def prune_damaged_entries(directory: Path, *, settled_s: float = _SETTLED_S) -> int:
    """Remove cache entries that can't be read; returns how many.

    Entries changed in the last ``settled_s`` seconds are left alone. Removing
    one another process is still writing would be harmless (it keeps writing to
    the unlinked file), but would cost that entry.
    """
    removed = 0
    try:
        paths = list(directory.glob("*-cache"))
    except OSError:
        return 0
    newest = time.time() - settled_s
    for path in paths:
        try:
            if path.stat().st_mtime <= newest and _damaged(path):
                path.unlink()
                removed += 1
        except OSError:
            continue  # Gone already, or not ours to read.
    if removed:
        (directory / WARMED_FILE).unlink(missing_ok=True)
        _logger.info("Removed %d damaged IK cache entries", removed)
    return removed


def enable_persistent_compilation_cache() -> None:
    """Point JAX at an on-disk compilation cache so XLA compiles survive restarts.

    Must be called before the first JIT compilation to benefit that compile.
    A cache dir already configured by the operator (via the
    ``JAX_COMPILATION_CACHE_DIR`` env var, which JAX latches into ``jax.config``
    at import time, or via code) is honored.
    """
    import jax

    if jax.config.jax_compilation_cache_dir:
        return

    directory = cache_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        prune_damaged_entries(directory)
    except OSError as e:
        _logger.warning(
            "Could not set up JAX compilation cache dir %s: %s", directory, e
        )
        return

    jax.config.update("jax_compilation_cache_dir", str(directory))
    # Cache every executable regardless of size or compile time — the solver
    # graph is the dominant cost, but the small FK kernels are free to keep too.
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    _logger.info("JAX persistent compilation cache: %s", directory)
