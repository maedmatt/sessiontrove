"""Discovery of the harness modules in :mod:`sessiontrove.harnesses`."""

from __future__ import annotations

import importlib
import pkgutil

from sessiontrove import harnesses
from sessiontrove.harness import Harness, check_directory_name


def load_harnesses() -> tuple[Harness, ...]:
    """Return the harness of every module in the package, ordered by name.

    A module whose name starts with an underscore holds code that several
    harnesses share, and is not loaded as a harness.
    """
    found: dict[str, Harness] = {}
    for module_info in pkgutil.iter_modules(harnesses.__path__):
        if module_info.name.startswith("_"):
            continue
        module_name = f"{harnesses.__name__}.{module_info.name}"
        harness = _load_harness(module_name)
        if harness.name in found:
            raise ValueError(
                f"{module_name} uses the harness name {harness.name!r}, which "
                "another module already uses. Give each harness its own name."
            )
        found[harness.name] = harness
    return tuple(found[name] for name in sorted(found))


def select_harnesses(
    harnesses: tuple[Harness, ...], names: list[str] | None
) -> tuple[Harness, ...]:
    """Return the harnesses with the given names, or all of them for None."""
    if names is None:
        return harnesses
    known = {harness.name: harness for harness in harnesses}
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise ValueError(
            f"unknown harness: {', '.join(unknown)}. "
            f"Available harnesses: {', '.join(known)}."
        )
    return tuple(known[name] for name in sorted(set(names)))


def _load_harness(module_name: str) -> Harness:
    """Import one harness module and return its ``HARNESS`` constant."""
    harness = getattr(importlib.import_module(module_name), "HARNESS", None)
    if not isinstance(harness, Harness):
        raise TypeError(
            f"{module_name} must define HARNESS, an instance of a Harness "
            f"subclass, got {harness!r}."
        )
    name = getattr(harness, "name", None)
    if not isinstance(name, str):
        raise TypeError(
            f"{type(harness).__name__} in {module_name} must set the class "
            "attribute name to a string."
        )
    check_directory_name(f"harness name {name!r} in {module_name}", name)
    return harness
