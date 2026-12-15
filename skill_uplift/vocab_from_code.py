"""Print the vocabularies a job's code defines, as JSON data.

Usage: python vocab_from_code.py SOURCE_DIR

Runs inside a throwaway container with no network, the job's source mounted
read-only and nothing else of the evaluation (model_eval.py). A federated job
often fixes its vocabulary in code (a shared alphabet every site uses) and
never saves it, so the model's token IDs are known only from that code. Each
module's top-level code runs with any import the image cannot satisfy (for
example nvflare) replaced by a stub, and never as __main__. Every module-level
dict whose name ends in VOCAB and maps strings to ints is printed. The scorer
receives the result only as data and checks it like a saved vocab.json.

Standard library only: it runs in the task's image, not the harness's.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import json
import sys
import types
from pathlib import Path

MAX_FILES = 50


class _Stub(types.ModuleType):
    """A module, class, function or value that accepts any use."""

    __path__: list = []

    def __init__(self, name: str = "stub") -> None:
        super().__init__(name)

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Stub(f"{self.__name__}.{name}")

    def __call__(self, *args, **kwargs):
        return _Stub(self.__name__)

    def __getitem__(self, key):
        return _Stub(self.__name__)

    def __iter__(self):
        return iter(())

    def __mro_entries__(self, bases):
        return (object,)


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Last on the import path: a module the job's own code imports that nothing
    else can import becomes a stub. A library's optional import (pandas trying
    pytz) still fails as usual, so the library keeps its own fallback."""

    def __init__(self, source: Path) -> None:
        self.source = str(source.resolve())

    def find_spec(self, name, path, target=None):
        frame = sys._getframe(1)
        while frame and frame.f_code.co_filename.startswith("<frozen importlib"):
            frame = frame.f_back
        if frame is None or not frame.f_code.co_filename.startswith(self.source):
            return None
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return _Stub(spec.name)

    def exec_module(self, module):
        pass


def vocabularies(source: Path) -> list[dict]:
    """Vocabularies defined in the job's modules: the source folder and its subfolders."""
    sys.meta_path.append(_StubFinder(source))
    found = []
    folders = [source, *sorted(p for p in source.iterdir() if p.is_dir())]
    files = [p for folder in folders for p in sorted(folder.glob("*.py"))][:MAX_FILES]
    for n, path in enumerate(files):
        sys.path.insert(0, str(path.parent))
        name = f"_job_module_{n}"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses and typing look the module up here
        try:
            spec.loader.exec_module(module)
        except BaseException:  # a module that fails at import defines nothing usable
            continue
        finally:
            sys.path.remove(str(path.parent))
            sys.modules.pop(name, None)
        for name, value in vars(module).items():
            if (name.upper().endswith("VOCAB") and isinstance(value, dict) and value
                    and all(isinstance(k, str) and type(v) is int for k, v in value.items())
                    and value not in found):
                found.append(dict(value))
    return found


def main() -> None:
    out = sys.stdout
    sys.stdout = sys.stderr  # the job's own prints must not mix into the data
    found = vocabularies(Path(sys.argv[1]))
    out.write(json.dumps(found) + "\n")


if __name__ == "__main__":
    main()
