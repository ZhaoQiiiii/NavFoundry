"""Explicit operator registry. Configurations cannot import arbitrary Python."""
from dataclasses import asdict, dataclass
from importlib import import_module

CATEGORIES = ("acquisition", "processing", "alignment", "annotation", "segmentation", "conversion", "evaluation")


@dataclass(frozen=True)
class Operator:
    name: str
    category: str
    target: str
    resource: str = "cpu"
    availability: str = "implemented"
    limitation: str = ""


class OperatorRegistry:
    def __init__(self, operators):
        self._operators = {}
        for op in operators:
            if op.name in self._operators or op.category not in CATEGORIES:
                raise ValueError("invalid_operator_registration")
            self._operators[op.name] = op

    def get(self, name):
        if name not in self._operators:
            raise ValueError("unknown_operator")
        return self._operators[name]

    def invoke(self, name, *args, **kwargs):
        op = self.get(name)
        if op.availability != "implemented":
            raise ValueError("operator_not_implemented")
        module, function = op.target.split(":", 1)
        return getattr(import_module(module), function)(*args, **kwargs)

    def describe(self):
        return [asdict(op) for op in self._operators.values()]
