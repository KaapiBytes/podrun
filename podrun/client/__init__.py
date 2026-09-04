"""Instance-side API. This is what user training / inference code imports.

    from podrun.client import Run
    run = Run()                      # reads PODRUN_* env, /etc/podrun.env
    run.status(phase="training")
    for step, batch in enumerate(loader):
        ...
        if step % 500 == 0:
            run.heartbeat()
            run.checkpoint(ckpt_dir, step=step)
    run.done(metrics={...})

Everything here is best-effort with respect to the store (INV-19): a failed
push is logged, never raised. Checkpoints update `latest` last (INV-18).

The watchdog (`podrun.client.watchdog`) is a separate process and must not
depend on this module being used (INV-20) -- so the re-exports below are
lazy: `python3 -m podrun.client.watchdog` never executes `run.py`.
"""

from __future__ import annotations

__all__ = ["Run", "load_env"]


def __getattr__(name):  # PEP 562 lazy re-export; keeps INV-20 literal
    if name in __all__:
        from . import run as _run
        return getattr(_run, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
