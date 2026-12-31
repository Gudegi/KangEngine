"""Compare public Python paths, stubs, guide references and rendered API entries."""

import ast
from collections import Counter, defaultdict
from importlib import import_module
import inspect
import json
from pathlib import Path
import platform
import re
import sys

import kangengine as ke
from markdown_it import MarkdownIt

from check_examples import DOCS, sources
from check_site import SPHINX, gap_keys

sys.path.insert(0, str(SPHINX))
from stub_docstrings import load_stub_signatures  # noqa: E402

PACKAGE = Path(ke.__file__).parent


def resolve(path):
    value = ke
    for name in path.split(".")[1:]:
        if inspect.ismodule(value) and not hasattr(value, name):
            module = f"{value.__name__}.{name}"
            if PACKAGE.joinpath(*module.split(".")[1:]).with_suffix(".py").is_file():
                import_module(module)
        value = getattr(value, name)
    return value


def guide_paths():
    names = set()
    parser = MarkdownIt()
    for path, text in sources(DOCS):
        if "api" in path.relative_to(DOCS).parts:
            continue
        names.update(
            "kangengine." + match
            for match in re.findall(r"\bke\.([a-zA-Z]\w*(?:\.\w+)*)", text)
        )
        # Reusing "world" in another example does not imply the same owner type.
        for block in parser.parse(text):
            if block.type != "fence" or block.info != "python":
                continue
            code = block.content
            for variable, owner in re.findall(
                r"\b((?:self\.)?\w+): ke\.([\w.]+)", code
            ):
                calls = re.findall(rf"(?<![.\w]){re.escape(variable)}\.(\w+)\(", code)
                names.update(f"kangengine.{owner}.{method}" for method in calls)
            for method in re.findall(r"\bapp\.scene\.(\w+)\(", code):
                names.add(f"kangengine.SceneContext.{method}")
    return names


def stub_names(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            names.update(a.name for a in node.names if a.name == a.asname)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def public_paths(gaps):
    exports = {}
    stubs = set()
    skipped = {}
    if not ke.scene.has_usd_support():
        skipped["kangengine.scene.USDScene"] = "requires a USD build"
    if not hasattr(ke.physics, "aggregate_contact_sensors_cuda"):
        skipped["kangengine.physics.aggregate_contact_sensors_cuda"] = (
            "requires a CUDA build"
        )
    seen = set()

    def visit(module, path):
        if id(module) in seen:
            return
        seen.add(id(module))
        public = set(getattr(module, "__all__", ()))
        if module is ke.imgui or module is ke.keys:
            public.update(name for name in dir(module) if not name.startswith("_"))
        base = PACKAGE.joinpath(*path.split(".")[1:])
        stub = base / "__init__.pyi" if base.is_dir() else base.with_suffix(".pyi")
        if stub.is_file():
            declared = stub_names(stub)
            stubs.update(
                f"{path}.{name}" for name in declared if not name.startswith("_")
            )
            gaps["missing_stub"].update(f"{path}.{name}" for name in public - declared)
        for name in sorted(public):
            qualified = f"{path}.{name}"
            try:
                value = getattr(module, name)
            except ImportError as error:
                if not qualified.startswith("kangengine.adapters."):
                    raise
                skipped[qualified] = str(error)
                continue
            if inspect.ismodule(value):
                visit(value, qualified)
            else:
                exports[qualified] = value

    visit(ke, "kangengine")
    return exports, stubs, skipped


def check_stubs(exports, stubs, skipped, gaps):
    # Use the same public stub signatures that Sphinx reads, including submodules.
    signatures = load_stub_signatures(PACKAGE.parent)
    stubs.update(name for name in signatures if "._" not in name)
    forwarded = {}
    for name in stubs:
        if name in exports or name in skipped:
            continue
        try:
            resolve(name)
        except AttributeError:
            # Physics wrappers forward unwrapped instance methods to their native types.
            owner, _, member = name.rpartition(".")
            native = owner.replace("kangengine.physics.", "kangengine.physics.Native")
            if (
                owner in exports
                and native in exports
                and hasattr(exports[owner], "__getattr__")
                and hasattr(exports[native], member)
            ):
                forwarded[name] = f"{native}.{member}"
            else:
                gaps["stub_without_runtime"].add(name)
    return forwarded


def check_exports(exports, symbols, gaps):
    # Group only callable identities. Equal constants need separate public paths.
    paths = defaultdict(list)
    for name, value in exports.items():
        if callable(value):
            paths[id(value)].append(name)
    aliases = {}
    for group in paths.values():
        primary = min(group, key=lambda p: (p not in symbols, p.count("."), p))
        aliases.update({name: primary for name in group if name != primary})

    inherited = {}
    for name, value in exports.items():
        if name in aliases:
            continue
        if name not in symbols:
            gaps["missing_export"].add(name)
        if not inspect.isclass(value):
            continue
        # Include mixins, but exclude methods inherited from Python and third parties.
        for owner in value.__mro__:
            if "kangengine" not in owner.__module__:
                continue
            for member, descriptor in vars(owner).items():
                if member.startswith("_") or not inspect.isroutine(descriptor):
                    continue
                path = f"{name}.{member}"
                if owner is not value:
                    if inspect.getattr_static(value, member) is not descriptor:
                        continue
                    base = f"{owner.__module__}.{owner.__qualname__}.{member}"
                    inherited[path] = base
                    if base in symbols:
                        continue
                if path not in symbols:
                    gaps["missing_method"].add(path)
    return aliases, inherited


def collect_inventory(symbols, gaps):
    exports, stubs, skipped = public_paths(gaps)
    forwarded = check_stubs(exports, stubs, skipped, gaps)
    aliases, inherited = check_exports(exports, symbols, gaps)

    # A guide may use an enum member or an alias with a different documented path.
    guide = guide_paths()
    for name in sorted(guide):
        if any(name == key or name.startswith(key + ".") for key in skipped):
            continue
        if name in forwarded:
            if name not in symbols and forwarded[name] not in symbols:
                gaps["missing_guide"].add(name)
            continue
        try:
            value = resolve(name)
        except AttributeError:
            gaps["unknown_guide"].add(name)
            continue
        if inspect.ismodule(value):
            continue
        owner, _, member = name.rpartition(".")
        owner_type = resolve(owner)
        if inspect.isclass(owner_type):
            if isinstance(value, owner_type):
                name = owner
            elif owner in aliases:
                name = f"{aliases[owner]}.{member}"
        name = aliases.get(name, name)
        if name not in symbols and inherited.get(name) not in symbols:
            gaps["missing_guide"].add(name)

    callables = {
        name for name, kind in symbols.items() if kind in {"method", "function"}
    }
    for name in callables - skipped.keys() - forwarded.keys():
        try:
            resolve(name)
        except AttributeError:
            gaps["unknown_html"].add(name)

    return {
        "platform": f"{sys.platform} {platform.machine()}",
        "counts": {
            "exports": len(exports),
            "stub_names": len(stubs),
            "guide": len(guide),
            "html": len(symbols),
            "functions_and_methods": len(callables),
        },
        "callables": sorted(callables),
        "html_kinds": dict(Counter(symbols.values())),
        "aliases": aliases,
        "inherited": inherited,
        "forwarded": forwarded,
        "skipped": skipped,
    }


def compare_inventory(symbols, gaps, report):
    data = collect_inventory(symbols, gaps)
    issues = sorted(gap_keys(gaps))
    previous = json.loads(report.read_text()) if report.is_file() else {}
    earlier = set(previous.get("gaps", ()))
    unavailable = {
        issue
        for issue in earlier
        if any(
            issue.split(" ", 1)[1] == path
            or issue.split(" ", 1)[1].startswith(path + ".")
            for path in data["skipped"]
        )
    }
    data.update(
        gaps=issues,
        new=sorted(set(issues) - earlier),
        resolved=sorted(earlier.difference(issues, unavailable)),
        unverified=sorted(unavailable),
    )
    report.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    print(f"API {data['counts']}, {len(issues)} gaps. See {report}")
    for name, reason in sorted(data["skipped"].items()):
        print(f"SKIP {name} ({reason})")
    return [f"API gap: {issue}" for issue in issues]
