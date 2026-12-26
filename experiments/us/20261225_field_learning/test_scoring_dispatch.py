"""Check every scoring call without any data access or scoring side effects."""

import ast
import importlib
import inspect
from pathlib import Path

import holdout


def test_stages_dispatch(monkeypatch):
    sample, observations, latitude, manifest = (object() for _ in range(4))
    prepared = (sample, observations, latitude, holdout.EVIDENCE)
    monkeypatch.setattr(holdout, "prepare", lambda: prepared)
    monkeypatch.setattr(holdout, "read", lambda path: {"content": manifest})
    calls = set()

    def intercept(module, name):
        signature = inspect.signature(getattr(module, name))
        key = (module.__name__, name)

        def check(*args, **kw):
            signature.bind(*args, **kw)
            assert args[:2] == prepared[:2], key
            assert holdout.EVIDENCE in args, key
            assert key not in calls
            calls.add(key)

        monkeypatch.setattr(module, name, check)

    program = ast.parse(Path(holdout.__file__).read_text(encoding="utf8"))
    targets = {
        (n.func.value.id, n.func.attr)
        for n in ast.walk(program)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.attr in ("run", "western")
    }
    for module, name in targets:
        intercept(importlib.import_module(module), name)
    verified = []
    monkeypatch.setattr(holdout, "verify_target", lambda: verified.append(True))
    for stage in ("records", "means", "increments", "joint", "checks"):
        holdout.run(stage)
    assert len(targets) >= 35
    assert calls == targets
    assert verified == [True]
