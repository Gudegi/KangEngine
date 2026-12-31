"""Validate the Sphinx page set, local navigation and API summary destinations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import posixpath
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from bs4 import BeautifulSoup

from check_api_output import REQUIRED_PAGES

SPHINX = Path(__file__).resolve().parents[1] / "sphinx"
BASE_URL = "https://gudegi.github.io/KangEngine/"
HELPERS = {"genindex", "py-modindex", "search"}
DEMOS = {"demos/scene/index.html", "demos/rigid-body/index.html"}


def gap_keys(gaps):
    return {f"{issue} {name}" for issue, names in gaps.items() for name in names}


def source_pages():
    pages = {"index", "examples/index"} | {f"api/{name}" for name in REQUIRED_PAGES}
    for path in (SPHINX / "guide").rglob("*"):
        if path.suffix in {".md", ".rst"}:
            pages.add(path.relative_to(SPHINX).with_suffix("").as_posix())
    return pages


def compare(label, expected, actual):
    found = set(actual)
    errors = [f"{label}: missing {name}" for name in sorted(expected - found)]
    errors.extend(f"{label}: unexpected {name}" for name in sorted(found - expected))
    if len(found) != len(actual):
        errors.append(f"{label}: duplicate entries")
    return errors


def check_indexes(site, pages):
    search = (site / "searchindex.js").read_text().strip()
    index = json.loads(search.removeprefix("Search.setIndex(").removesuffix(")"))
    errors = compare("searchindex.js", pages, index["docnames"])
    sitemap = ElementTree.parse(site / "sitemap.xml")
    urls = [item.text for item in sitemap.findall(".//{*}loc")]
    expected = {f"{BASE_URL}{page}.html" for page in pages | HELPERS}
    errors.extend(compare("sitemap.xml", expected, urls))
    return errors


def read_api(page, soup, symbols, gaps):
    for tag in soup.select("dt.sig[id]"):
        symbols[tag["id"]] = tag.parent["class"][-1]
    if page == "api/simulation.html":
        for owner, fields in (
            (
                "ContactSensorData",
                ("contact_count", "in_contact", "normal_impulse", "sim_dt", "friction_impulse"),
            ),
            ("JointWrenchSensorData", ("wrench", "force", "torque")),
        ):
            for field in fields:
                name = f"kangengine.sim.{owner}.{field}"
                term = soup.find("dt", id=name)
                body = term.find_next_sibling("dd") if term else None
                if body is None or not body.get_text(strip=True):
                    gaps["empty"].add(name)
    for entry in soup.select("dl.py.function, dl.py.method"):
        name = entry.dt["id"]
        body = entry.find("dd", recursive=False)
        if body is None or not body.get_text(strip=True):
            gaps["empty"].add(name)
        else:
            fields = body.find("dl", class_="field-list")
            if (
                fields
                and body.get_text(strip=True) == fields.get_text(strip=True)
                and [
                    term.get_text(strip=True).rstrip(":")
                    for term in fields.select("dt")
                ]
                == ["Return type"]
            ):
                gaps["return_only"].add(name)

    for row in soup.select("table.autosummary tr"):
        title, description = row.find_all("td", recursive=False)
        label = title.get_text(strip=True)
        key = f"{page}#{label}"
        link = title.find("a", href=True)
        if not link:
            gaps["unlinked_summary"].add(key)
        else:
            target = unquote(urlsplit(link["href"]).fragment)
            if (
                target != link.get("title", target)
                or not target.startswith("kangengine.")
                or not target.endswith("." + label)
            ):
                gaps["wrong_summary"].add(f"{key} -> {link['href']}")
        if not description.get_text(strip=True):
            gaps["empty_summary"].add(key)


def local_target(page, url):
    parts = urlsplit(url)
    if parts.scheme or parts.netloc:
        return None
    path = unquote(parts.path)
    target = (
        posixpath.normpath(posixpath.join(posixpath.dirname(page), path))
        if path
        else page
    )
    if path.endswith("/"):
        target += "/index.html"
    return target, unquote(parts.fragment)


def check_site(site, packaged=False):
    pages = source_pages()
    errors = check_indexes(site, pages)
    # Standalone ownership verification files and the bundled viewers are not Sphinx pages.
    extra_html = {file.name for file in SPHINX.glob("*.html")}
    html = {
        path.relative_to(site).as_posix()
        for path in site.rglob("*.html")
        if path.relative_to(site).parts[0] != "demos"
    }
    expected = {f"{name}.html" for name in pages | HELPERS}
    errors.extend(compare("HTML", expected, html - extra_html))
    python_guides = set()
    anchors = {}
    links = set()
    symbols = {}
    gaps = defaultdict(set)
    for page in sorted(expected & html):
        path = site / page
        soup = BeautifulSoup(path.read_text(), "html.parser")
        anchors[page] = {tag["id"] for tag in soup.find_all(id=True)}
        if page.startswith("guide/") and soup.select_one("article .highlight-python"):
            python_guides.add(page)
        if page.startswith("api/"):
            read_api(page, soup, symbols, gaps)
        for tag in soup.select("a[href], img[src], iframe[src], iframe[data-src]"):
            url = tag.get("href") or tag.get("src") or tag.get("data-src", "")
            destination = local_target(page, url)
            if destination:
                links.add((page, *destination))

    for page, target, fragment in sorted(links):
        if not packaged and target in DEMOS:
            continue
        if target.startswith(("/", "../")) or not (site / target).is_file():
            errors.append(f"{page}: missing target {target}")
        elif (
            fragment
            and target.endswith(".html")
            and fragment not in anchors.get(target, set())
        ):
            errors.append(f"{page}: missing anchor {target}#{fragment}")
    # Each Python guide must reach an object definition and have a way back.
    paths = {(page, target) for page, target, _ in links}
    linked_guides = {
        page
        for page, target, symbol in links
        if target.startswith("api/")
        and symbol.startswith("kangengine.")
        and (target, page) in paths
    }
    for page in sorted(python_guides - linked_guides):
        errors.append(f"{page}: missing two-way guide and API detail links")
    print(f"Checked {len(python_guides)} Python guide round trips")
    if packaged:
        errors.extend(
            f"missing demo {demo}"
            for demo in sorted(DEMOS)
            if not (site / demo).is_file()
        )
    print(
        f"Checked {len(anchors)} HTML pages, {len(pages)} search entries, "
        f"{len(pages | HELPERS)} sitemap URLs and {len(links)} local links"
    )
    return errors, symbols, gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--packaged", action="store_true")
    args = parser.parse_args()
    errors, _, gaps = check_site(args.site, args.packaged)
    errors.extend(f"API gap: {issue}" for issue in sorted(gap_keys(gaps)))
    if errors:
        raise SystemExit("\n".join(errors))
    print("PASS site")


if __name__ == "__main__":
    main()
