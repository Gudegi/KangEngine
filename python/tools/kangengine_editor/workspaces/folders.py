"""Inspect source folders without importing code until the user enables them."""

from dataclasses import dataclass
from importlib import import_module, util
from pathlib import Path
import re
import sys
import tomllib


ENTRY_GROUP = "kangengine.editor_addons"
ADDON_ID = re.compile(r"[\w.-]+")


def _package_entry(root, module):
    # Check the declared target without importing its parent package.
    parts = module.split(".")
    for base in (root / "src", root):
        entry = base / parts[0] / "__init__.py"
        if len(parts) == 1 and not entry.is_file():
            entry = base / f"{module}.py"
        if not entry.is_file():
            continue
        target = base.joinpath(*parts)
        if len(parts) == 1 or (target / "__init__.py").is_file() or target.with_suffix(".py").is_file():
            return entry
        break
    raise ValueError(f"Missing local add-on module: {module}")


@dataclass(frozen=True)
class Folder:
    root: Path
    name: str
    module: str
    entry: Path

    @classmethod
    def read(cls, root: Path):
        if not root.is_dir() or root.resolve() != root:
            raise ValueError("Folder missing or moved. Register its current location.")
        script = root / "addon.py"
        if script.is_file():
            name = root.name
            module = "_ke_addon_" + name.replace(".", "_")
            entry = script
        else:
            manifest = root / "pyproject.toml"
            if not manifest.is_file():
                raise ValueError("Select a folder containing addon.py or an add-on pyproject.toml.")
            with manifest.open("rb") as stream:
                config = tomllib.load(stream)
            try:
                points = config["project"]["entry-points"][ENTRY_GROUP]
                (name, module), = points.items()
            except (KeyError, TypeError, AttributeError, ValueError):
                raise ValueError(f'Expected one module in [project.entry-points."{ENTRY_GROUP}"].') from None
            if not isinstance(module, str) or not all(p.isidentifier() for p in module.split(".")):
                raise ValueError("Use a Python module name for the add-on entry point.")
            entry = _package_entry(root, module)
        if not ADDON_ID.fullmatch(name):
            raise ValueError("Use letters, digits, dots, dashes or underscores for the add-on ID.")
        if not entry.resolve().is_relative_to(root):
            raise ValueError(f"Missing local package file: {entry}")
        return cls(root, name, module, entry)

    def matches_install(self, point):
        if isinstance(point, Path) or point.value != self.module:
            return False
        try:
            spec = util.find_spec(self.module.partition(".")[0])
        except ValueError:
            # A module injected by a host may have no import specification.
            return False
        return bool(spec and spec.origin and Path(spec.origin).resolve() == self.entry)

    def load(self):
        # Pin the package to the chosen directory without exposing sibling modules on sys.path.
        package = self.module.partition(".")[0]
        if package in sys.modules:
            if getattr(sys.modules[package], "__file__", None) != str(self.entry):
                raise ImportError(f"Package {package} is already loaded from another location.")
            return import_module(self.module)
        spec = util.spec_from_file_location(
            package, self.entry, submodule_search_locations=[str(self.entry.parent)]
        )
        module = util.module_from_spec(spec)
        sys.modules[package] = module
        try:
            spec.loader.exec_module(module)
            return import_module(self.module)
        except BaseException:
            for key in tuple(sys.modules):
                if key == package or key.startswith(package + "."):
                    del sys.modules[key]
            raise
