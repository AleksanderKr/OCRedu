"""Named components and the text notation used to configure them."""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import Any, ClassVar


@dataclass
class Component:
    """Base class for preprocessing steps, OCR engines and correctors."""

    name: ClassVar[str] = ""

    @classmethod
    def available(cls) -> bool:
        """Tell whether the libraries needed by this component are installed."""
        return True

    def params(self) -> dict[str, Any]:
        """Return the current parameter values."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


class Registry:
    """A collection of component classes that can be created by name."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.classes: dict[str, type[Component]] = {}

    def add(self, cls: type[Component]) -> type[Component]:
        """Register a class. Can be used as a decorator."""
        self.classes[cls.name] = cls
        return cls

    def create(self, name: str, **params: Any) -> Any:
        """Create a component from its name and parameters."""
        if name not in self.classes:
            raise ValueError(f"Unknown {self.kind} {name!r}, available: {sorted(self.classes)}")
        cls = self.classes[name]
        allowed = [f.name for f in fields(cls)]
        unknown = sorted(set(params) - set(allowed))
        if unknown:
            raise ValueError(f"{name}: unknown parameters {unknown}, allowed: {allowed}")
        if not cls.available():
            raise RuntimeError(f"The {self.kind} {name!r} is not installed or not configured")
        return cls(**params)

    def parse(self, spec: str, **defaults: Any) -> Any:
        """Create a component from text such as "binarize:method=sauvola:k=0.3"."""
        name, *pairs = re.split(r"[:;](?=\w+=)", spec.strip())
        params = dict(defaults)
        for pair in pairs:
            key, value = pair.split("=", 1)
            params[key] = parse_value(value.strip())
        return self.create(name, **params)


def parse_value(text: str) -> Any:
    """Convert text to a bool, None or a number when possible."""
    constants = {"true": True, "false": False, "none": None}
    if text.lower() in constants:
        return constants[text.lower()]
    for number in (int, float):
        try:
            return number(text)
        except ValueError:
            pass
    return text
