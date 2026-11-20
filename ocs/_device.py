"""Device selection and the persistent compilation cache, read once at import.

``OCS_DEVICE`` chooses the JAX platform before JAX initializes its backends:
``auto`` (the default) keeps whatever JAX finds, ``gpu`` asks for CUDA, and
``cpu`` hides the GPU.  :func:`use_device` does the same from Python, for
notebooks, and must be called before the first array is created.  An
explicit ``JAX_PLATFORMS`` in the environment is never overridden.

Unless ``OCS_COMPILE_CACHE`` is ``0``, ``off`` or ``false``, JAX's persistent
compilation cache is turned on under ``$OCS_CACHE_DIR``, else
``$XDG_CACHE_HOME/ocs/jax_cache``, else ``~/.cache/ocs/jax_cache``, so that a
second process with the same program shapes skips the compile.  Nothing in a
solve changes: the cache stores compiled executables, never numbers.  The
timings marked "first use" in the paper were taken without it.
"""
from __future__ import annotations

import os
import warnings

DEVICE_CHOICES = ("auto", "gpu", "cpu")
_JAX_PLATFORM = {"gpu": "cuda", "cpu": "cpu"}


def _jax_backends_initialized() -> bool:
    try:
        import sys
        jax = sys.modules.get("jax")
        if jax is None:
            return False
        from jax._src import xla_bridge  # noqa: PLC0415
        return bool(getattr(xla_bridge, "_backends", None))
    except Exception:  # pragma: no cover - defensive
        return False


def requested_device() -> str:
    """The ``OCS_DEVICE`` setting, validated (``auto`` when unset)."""
    value = os.environ.get("OCS_DEVICE", "auto").strip().lower() or "auto"
    if value not in DEVICE_CHOICES:
        raise ValueError(f"OCS_DEVICE must be one of {DEVICE_CHOICES}, got {value!r}")
    return value


def use_device(device: str) -> str:
    """Choose ``auto``, ``gpu`` or ``cpu`` before JAX starts; returns the choice.

    Raises ``RuntimeError`` when JAX has already initialized its backends,
    since the platform cannot change afterwards, and leaves an explicit
    ``JAX_PLATFORMS`` from the environment untouched.
    """
    device = str(device).strip().lower()
    if device not in DEVICE_CHOICES:
        raise ValueError(f"device must be one of {DEVICE_CHOICES}, got {device!r}")
    if device == "auto":
        return device
    if _jax_backends_initialized():
        raise RuntimeError("JAX has already initialized its backends; set OCS_DEVICE or call "
                           "ocs.use_device before the first JAX array is created")
    if os.environ.get("JAX_PLATFORMS"):
        warnings.warn(f"JAX_PLATFORMS={os.environ['JAX_PLATFORMS']!r} is set in the environment and takes "
                      f"precedence over device={device!r}", stacklevel=2)
        return device
    _set_platform(_JAX_PLATFORM[device])
    return device


def _set_platform(platform: str) -> None:
    """Point JAX at ``platform`` for this process and its children.

    JAX reads ``JAX_PLATFORMS`` once, when it is imported, so a process that
    imported JAX before OCS also needs the config value set; both are done.
    """
    os.environ["JAX_PLATFORMS"] = platform
    import sys  # noqa: PLC0415
    if "jax" in sys.modules:
        try:
            sys.modules["jax"].config.update("jax_platforms", platform)
        except Exception:  # pragma: no cover - a JAX without this option
            pass


def cache_enabled() -> bool:
    return os.environ.get("OCS_COMPILE_CACHE", "1").strip().lower() not in ("0", "off", "false", "no")


def cache_dir() -> str:
    explicit = os.environ.get("OCS_CACHE_DIR")
    if explicit:
        return os.path.expanduser(explicit)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "ocs", "jax_cache")


def enable_compile_cache() -> str | None:
    """Turn on JAX's persistent compilation cache; returns its directory, or None."""
    if not cache_enabled():
        return None
    path = cache_dir()
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".ocs_write_probe")
        with open(probe, "w") as fh:
            fh.write("ok")
        os.remove(probe)
    except OSError:
        return None
    try:
        import jax  # noqa: PLC0415
        jax.config.update("jax_compilation_cache_dir", path)
        min_secs = float(os.environ.get("OCS_COMPILE_CACHE_MIN_SECS", "1.0"))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", min_secs)
    except Exception:  # an older or newer JAX without these options keeps working without the cache
        return None
    return path


def configure_from_environment() -> dict:
    """Apply ``OCS_DEVICE`` and the compile cache; called once by ``ocs``."""
    device = requested_device()
    if device != "auto" and not os.environ.get("JAX_PLATFORMS") and not _jax_backends_initialized():
        _set_platform(_JAX_PLATFORM[device])
    return {"device": device, "compile_cache_dir": enable_compile_cache()}
