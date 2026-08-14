from typing import Dict, Generic, Iterable, TypeVar


T = TypeVar("T")


class AlgorithmRegistry(Generic[T]):
    def __init__(self, category: str):
        self.category = category
        self._implementations: Dict[str, T] = {}

    def register(self, name: str, implementation: T) -> T:
        if name in self._implementations:
            raise ValueError(f"Duplicate {self.category} algorithm: {name}")
        self._implementations[name] = implementation
        return implementation

    def get(self, name: str) -> T:
        try:
            return self._implementations[name]
        except KeyError as exc:
            choices = ", ".join(sorted(self._implementations))
            raise ValueError(
                f"Unknown {self.category} algorithm {name!r}; choose from: {choices}"
            ) from exc

    def names(self) -> Iterable[str]:
        return tuple(sorted(self._implementations))

