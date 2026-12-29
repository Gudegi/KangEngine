"""Mirror the UI resources owned by the Python build without rewriting unchanged files."""

import filecmp
from pathlib import Path
import shutil
import sys


def sync_directory(source: Path, output: Path) -> None:
    entries = {path.name: path for path in source.iterdir() if not path.name.startswith(".")}
    output.mkdir(parents=True, exist_ok=True)

    # Drop old names and handle files that became directories or vice versa.
    for target in output.iterdir():
        original = entries.get(target.name)
        if target.is_symlink():
            target.unlink()
        elif original is None or original.is_dir() != target.is_dir():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()

    for name, original in entries.items():
        target = output / name
        if original.is_dir():
            sync_directory(original, target)
        elif not target.exists() or not filecmp.cmp(original, target, shallow=False):
            shutil.copy2(original, target)


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    for folder in ("shaders", "fonts", "branding"):
        # Never prune files through a link to a source tree.
        if output.is_symlink() or (output / folder).is_symlink():
            raise ValueError(f"Expected a build directory at {output / folder}")
        sync_directory(source / folder, output / folder)
