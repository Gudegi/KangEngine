from __future__ import annotations

import hashlib
import importlib
import inspect
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from bs4 import BeautifulSoup
from docutils import nodes
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from sphinx import addnodes
from sphinx.pycode import ModuleAnalyzer

CONF_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CONF_DIR))

from native_docstrings import DESCRIPTIONS  # noqa: E402
from stub_docstrings import (  # noqa: E402
    load_stub_docstrings,
    load_stub_signatures,
    stub_docstring_fingerprint,
    stub_signature_fingerprint,
)

ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = ROOT / "python"
_STUB_DOCSTRINGS = load_stub_docstrings(PYTHON_DIR)
# These slotted dataclasses are re-exported as kangengine.sim. Autodoc looks
# in sim/__init__.py for field comments, so read them from the defining files.
for _sensor_module in ("sensor", "joint_wrench"):
    _sensor_source = PYTHON_DIR / "kangengine/sim" / f"{_sensor_module}.py"
    _analyzer = ModuleAnalyzer.for_file(_sensor_source, f"kangengine.sim.{_sensor_module}")
    for (_owner, _field), _lines in _analyzer.find_attr_docs().items():
        if _owner in {"ContactSensorData", "JointWrenchSensorData"}:
            _STUB_DOCSTRINGS[f"kangengine.sim.{_owner}.{_field}"] = _lines
_STUB_SIGNATURES = load_stub_signatures(PYTHON_DIR)
stub_docstrings_fingerprint = stub_docstring_fingerprint(_STUB_DOCSTRINGS)
stub_signatures_fingerprint = stub_signature_fingerprint(_STUB_SIGNATURES)

sys.path.insert(0, str(PYTHON_DIR))

# The extension exposes imgui and keys as module-valued public attributes
# rather than importable Python packages. Register documentation-only aliases
# so autodoc indexes their members under the public paths.
import kangengine as _ke_docs  # noqa: E402

sys.modules.setdefault("kangengine.imgui", _ke_docs.imgui)
sys.modules.setdefault("kangengine.keys", _ke_docs.keys)

# A tagged build imports the installed wheel before Sphinx reads the config.
# Local builds must use the extension and wrappers in this checkout.
from kangengine._core import _ke as native_module  # noqa: E402

module_path = Path(_ke_docs.__file__).resolve()
extension_path = Path(native_module.__file__).resolve()
expected_package = PYTHON_DIR / "kangengine"
if (ROOT / ".git").exists():
    if module_path.parent != expected_package or extension_path.parent != expected_package:
        raise RuntimeError("Build the Python extension in this checkout before running Sphinx")
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--", "docs", "python", "bindings", "src", "web"], cwd=ROOT
    ):
        source_revision += " + local changes"
else:
    source_revision = "source archive"

source_version = tomllib.loads((PYTHON_DIR / "pyproject.toml").read_text())["project"]["version"]
release = source_version
version = release
project = "KangEngine"
author = "KangEngine contributors"
copyright = "2026, KangEngine contributors"

extensions = [
    "myst_parser",
    "sphinxcontrib.mermaid",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinx_sitemap",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

master_doc = "index"
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "api/app.md",
    "api/sensor.md",
]

html_theme = os.environ.get("KANGENGINE_SPHINX_THEME", "furo")
html_title = "KangEngine"
html_favicon = "../images/branding/favicon.ico"
html_baseurl = "https://gudegi.github.io/KangEngine/"
sitemap_url_scheme = "{link}"
templates_path = ["_templates"]
html_static_path = ["_static", "../images/branding"]
html_extra_path = [
    "robots.txt",
    "google90ea93bc97b66e82.html",
]
html_search_scorer = str(CONF_DIR / "search_score.js")
html_css_files = ["kangengine.css"]
html_js_files = ["kangengine-toc.js", "reset-reads.js"]


def gallery_examples():
    examples = tomllib.loads((CONF_DIR / "gallery.toml").read_text())
    for demo in examples.values():
        demo["files"] = []
        for listing in [demo, *demo.get("related", [])]:
            path, focus = listing["source"], listing["focus"]
            raw = (PYTHON_DIR / "examples" / path).read_bytes()
            code = raw.decode("utf-8")
            compile(code, path, "exec")
            lines = [i for i, text in enumerate(code.splitlines(), 1) if focus in text]
            demo["files"].append({
                "filename": Path(path).name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "code": highlight(code, PythonLexer(), HtmlFormatter(hl_lines=lines[:1])),
            })
    return examples


html_context = {
    "gallery": gallery_examples(),
    "docs_target": release,
    "docs_channel": "Unreleased",
    "docs_revision": source_revision,
    "source_version": source_version,
    "github_repository_url": "https://github.com/Gudegi/KangEngine",
}
html_theme_options = {
    "top_of_page_buttons": ["view"],
    "light_logo": "logo.svg",
    "dark_logo": "logo-dark.svg",
    "sidebar_hide_name": True,
}

myst_enable_extensions = [
    "colon_fence",
    "deflist",
]
myst_fence_as_directive = ["mermaid"]

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

autosummary_generate = False
autodoc_member_order = "bysource"
autodoc_typehints = "none"
typehints_use_signature = True
typehints_use_signature_return = True
python_maximum_signature_line_length = 88
python_trailing_comma_in_multi_line_signatures = True
python_use_unqualified_type_names = True
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": False,
}

# The Python API reference expects the pybind11 extension to exist. Build it
# first with `make build_python` or `make build_usd_python`.
nitpicky = False

_PUBLIC_SIGNATURE_REPLACEMENTS = (
    ("typing.Annotated[numpy.typing.ArrayLike, numpy.float64]", "npt.ArrayLike"),
    ("Annotated[numpy.typing.ArrayLike, numpy.float64]", "npt.ArrayLike"),
    (
        "typing.Annotated[numpy.typing.ArrayLike, numpy.float32]",
        "npt.ArrayLike | torch.Tensor",
    ),
    (
        "typing.Annotated[numpy.typing.ArrayLike, numpy.int32]",
        "npt.ArrayLike | torch.Tensor",
    ),
    (
        "Annotated[numpy.typing.ArrayLike, numpy.float32]",
        "npt.ArrayLike | torch.Tensor",
    ),
    (
        "Annotated[numpy.typing.ArrayLike, numpy.int32]",
        "npt.ArrayLike | torch.Tensor",
    ),
    ("kangengine._core._ke.animation.", "kangengine.animation."),
    ("kangengine._kangengine.animation.", "kangengine.animation."),
    ("kangengine._core._ke.scene.", "kangengine.scene."),
    ("kangengine._kangengine.scene.", "kangengine.scene."),
    ("typing.SupportsFloat", "float"),
    ("typing.SupportsInt", "int"),
    ("SupportsFloat", "float"),
    ("SupportsInt", "int"),
    ("kangengine._core._ke.asset.", "kangengine.asset."),
    ("kangengine._kangengine.asset.", "kangengine.asset."),
    ("kangengine._core._ke.physics.", "kangengine.physics."),
    ("kangengine._kangengine.physics.", "kangengine.physics."),
    ("KE::Scene::PointLight", "Any"),
    ("KE::Scene::SpotLight", "Any"),
    ("kangengine._core._ke.", "kangengine."),
    ("kangengine._kangengine.", "kangengine."),
)


def _public_signature(text: str | None) -> str | None:
    if text is None:
        return None
    for private, public in _PUBLIC_SIGNATURE_REPLACEMENTS:
        text = text.replace(private, public)
    # pybind11 prints the address of these default-constructed settings.
    return re.sub(
        r"<kangengine\.physics\.(D6JointConfig|ConvexCookingOptions) object at 0x[0-9a-fA-F]+>",
        r"\1()",
        text,
    )


def _stub_name(name: str) -> str:
    public = _public_signature(name) or name
    if public.startswith("kangengine.visual.SkinVisual."):
        return public.replace(".visual.", ".visual.skin.", 1)
    return public


def process_signature(app, what, name, obj, options, signature, return_annotation):
    stub_signature = _STUB_SIGNATURES.get(_stub_name(name))
    is_native = inspect.isbuiltin(obj) or type(obj).__module__ == "pybind11_builtins"
    if stub_signature is not None and not is_native:
        signature, return_annotation = stub_signature
        if what == "class":
            return_annotation = None
    signature = _public_signature(signature)
    return_annotation = _public_signature(return_annotation)

    if name.endswith(".__init__") and signature:
        first_comma = signature.find(",")
        if signature.startswith("(self:") and first_comma >= 0:
            signature = "(" + signature[first_comma + 1 :].lstrip()
        return_annotation = None

    return signature, return_annotation


def process_docstring(app, what, name, obj, options, lines):
    stub_docstring = _STUB_DOCSTRINGS.get(_stub_name(name))
    if stub_docstring is not None:
        lines[:] = stub_docstring
    elif name in DESCRIPTIONS and not any(line.strip() for line in lines):
        lines[:] = [DESCRIPTIONS[name]]
    lines[:] = [_public_signature(line) or "" for line in lines]

    constant_modules = {
        "kangengine.imgui": "Window flags",
        "kangengine.keys": "Key constants",
    }
    title = constant_modules.get(name)
    if what != "module" or title is None:
        return

    constants = [
        (member_name, getattr(obj, member_name))
        for member_name in dir(obj)
        if not member_name.startswith("_")
        and isinstance(getattr(obj, member_name), int)
    ]
    if not constants:
        return

    lines.extend(
        [
            "",
            title,
            "~" * len(title),
            "",
            ".. list-table::",
            "   :header-rows: 1",
            "   :widths: 70 30",
            "",
            "   * - Name",
            "     - Value",
        ]
    )
    for member_name, value in constants:
        lines.extend(
            [
                f"   * - .. py:data:: {member_name}",
                f"     - ``{value}``",
            ]
        )


def process_bases(app, name, obj, options, bases):
    bases[:] = [
        base
        for base in bases
        if base is not object and getattr(base, "__module__", "") != "pybind11_builtins"
    ]


def _documented_object(signature):
    module_name = signature.get("module")
    fullname = signature.get("fullname")
    if not module_name or not fullname:
        return None

    try:
        obj = importlib.import_module(module_name)
        for part in fullname.split("."):
            obj = getattr(obj, part)
        return obj
    except (AttributeError, ImportError):
        return None


def process_object_description(app, domain, objtype, contentnode):
    if domain != "py" or objtype not in {"class", "function"}:
        return
    for child in tuple(contentnode.children):
        if isinstance(child, nodes.paragraph) and child.astext() == "Bases:":
            contentnode.remove(child)

    description = contentnode.parent
    if not description.children:
        return
    signature = description.children[0]
    obj = _documented_object(signature)
    if obj is None:
        return

    is_native = inspect.isbuiltin(obj) or type(obj).__module__ == "pybind11_builtins"
    kind = "native" if is_native else "python"
    signature += nodes.inline(
        "",
        f"[{kind}]",
        classes=["api-origin", f"api-origin-{kind}"],
    )


def resolve_example_guide_links(app, relative_path, parent_docname, content):
    if relative_path != Path("../examples/INDEX.md"):
        return

    # The Sphinx examples page sits outside guide/, unlike the included source.
    for target in ("getting_started/", "simulation/", "animation/", "NEWTON.md"):
        content[0] = content[0].replace(f"](../{target}", f"](../guide/{target}")


def select_optional_apis(app, docname, source):
    if docname == "api/scene" and not _ke_docs.scene.has_usd_support():
        # Keep the availability check in builds where USDScene cannot be imported.
        start = "```{eval-rst}\n.. autoclass:: kangengine.scene.USDScene"
        before, marker, rest = source[0].partition(start)
        if marker:
            source[0] = before + rest.partition("\n```")[2]


# Keep old links on the same definition without registering retired Python APIs.
BOOKMARKS = {
    "guide/tools/SCENE_EDITOR": {"choose-a-task": "scene-editor", "find-a-section": "scene-editor"},
    "api/native_physics": {"native-physics-and-simulation-buffers": "physics-handles-and-simulation-buffers"},
    "index": {"kangengine-character-animation-and-gpu-parallel-physics-simulation": "kangengine"},
    "guide/advanced/PHYSX_GPU": {"examples-and-validation": "examples"},
    "guide/advanced/RUNTIME_ARCHITECTURE": {
        "simulation-track-externalbuffer": "external-state-track-externalbuffer",
    },
    "guide/scene_rendering/LOAD_ASSETS": {"usd-scenes": "static-usd-scenes"},
    "guide/scene_rendering/MATERIALS_TEXTURES": {
        "asset-source-materials": "store-texture-paths-in-an-asset",
        "shader-and-pipeline-sharing": "materials-share-built-in-shaders",
        "vertex-color-styles": "color-materials",
    },
    "api/material": {
        f"kangengine.material.VertexColorMaterial{suffix}": f"kangengine.material.ColorMaterial{suffix}"
        for suffix in ("", ".style", ".set_style")
    },
    "api/simulation": {
        "kangengine.sim.ForceSensor": "kangengine.sim.ContactSensor",
        "kangengine.sim.ForceSensor.force": "kangengine.sim.ContactSensorData.normal_force",
        "kangengine.sim.ForceSensor.impulse": "kangengine.sim.ContactSensor.normal_impulse",
        **{
            f"kangengine.sim.{owner}.add_force_sensor": f"kangengine.sim.{owner}.add_contact_sensor"
            for owner in ("KangSimWorld", "SimArticulation", "SimArticulationBatch", "SimRigid", "SimRigidBatch")
        },
    },
}


# Index the actual sections so Sphinx can extract a nonempty result preview.
SEARCH_SECTIONS = {
    "guide/CHANGELOG": (release, "release-" + release.replace(".", "-")),
    "guide/getting_started/INSTALLATION": ("install editor", "install-the-editor"),
    "guide/tools/editor/TIMELINE": ("move key", "move-a-pose-key-and-reopen-the-project"),
}


def add_search_section(app, doctree):
    if app.env.docname in SEARCH_SECTIONS:
        term, anchor = SEARCH_SECTIONS[app.env.docname]
        section = doctree.ids[anchor]
        section.append(addnodes.index(entries=[("single", term, anchor, "main", None)]))


def preserve_bookmarks(app, doctree, docname):
    if docname == "guide/tools/SCENE_EDITOR":
        # Only show a moved section's destination when following its old bookmark.
        section = next(doctree.findall(nodes.section))
        for child in [*app.env.toctree_includes[docname], "guide/tools/EDITOR_ADDONS"]:
            target = app.builder.get_relative_uri(docname, child)
            for link in app.env.tocs[child].findall(nodes.reference):
                anchor = link["anchorname"].removeprefix("#")
                if child.endswith("/EDITOR_ADDONS") and anchor not in {
                    "add-a-folder-or-install-a-package", "disable-or-remove-an-add-on"
                }:
                    continue
                if anchor:
                    destination = nodes.reference(
                        "", f"Go to {link.astext()}", refuri=f"{target}#{anchor}", internal=True,
                    )
                    section.insert(1, nodes.paragraph(
                        "", "", destination, ids=[anchor], classes=["moved-section"],
                    ))

    if docname not in BOOKMARKS:
        return
    targets = {
        identifier: node
        for kind in (nodes.section, addnodes.desc_signature)
        for node in doctree.findall(kind)
        for identifier in node["ids"]
    }
    for old, current in BOOKMARKS[docname].items():
        targets[current]["ids"].append(old)


def group_sidebar(app, pagename, templatename, context, doctree):
    # Sphinx flattens captions below the root toctree. Keep their original
    # positions without adding intermediate pages or more navigation levels.
    tree = BeautifulSoup(context["furo_navigation_tree"], "html.parser")
    links = {link["href"]: link for link in tree.find_all("a", href=True)}
    for parent in ("guide/simulation/INDEX", "api/index"):
        for group in app.env.tocs[parent].findall(addnodes.toctree):
            first = group["includefiles"][0]
            link = links[context["pathto"](first) or "#"]
            label = tree.new_tag("li", attrs={"class": "sidebar-group"})
            label.string = group["caption"]
            link.parent.insert_before(label)
    context["furo_navigation_tree"] = str(tree)


def size_editor_images(app, doctree):
    # Sphinx links scaled images to their full-resolution originals.
    for image in doctree.findall(nodes.image):
        if "/images/editor/" in image["uri"]:
            image["width"] = "100%"


def setup(app):
    app.add_config_value(
        "stub_docstrings_fingerprint", stub_docstrings_fingerprint, "env"
    )
    app.add_config_value(
        "stub_signatures_fingerprint", stub_signatures_fingerprint, "env"
    )
    # Run after sphinx-autodoc-typehints so the public stub remains the final
    # authority for facade signatures instead of partial runtime annotations.
    app.connect("autodoc-process-signature", process_signature, priority=900)
    # Filter class objects before sphinx-autodoc-typehints converts them to markup.
    app.connect("autodoc-process-bases", process_bases, priority=100)
    app.connect("source-read", select_optional_apis)
    app.connect("include-read", resolve_example_guide_links)
    app.connect("doctree-read", size_editor_images)
    app.connect("html-page-context", group_sidebar, priority=600)
    app.connect("doctree-read", add_search_section)
    app.connect("doctree-resolved", preserve_bookmarks)
    app.connect("object-description-transform", process_object_description)
    # Run before Napoleon so Google-style Args/Returns sections sourced from
    # stubs are converted exactly like runtime Python and native docstrings.
    app.connect("autodoc-process-docstring", process_docstring, priority=100)
    return {"parallel_read_safe": True}
