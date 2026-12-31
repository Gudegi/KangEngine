import json


def visit(page, url):
    page.call("Page.navigate", url=url)
    page.wait(
        f"location.href === {json.dumps(url)} && document.readyState === 'complete'"
    )
    page.wait(
        "document.fonts.status === 'loaded' && document.querySelector('article') !== null"
    )


def key(page, name):
    for kind in ("keyDown", "keyUp"):
        page.call(
            "Input.dispatchKeyEvent",
            type=kind,
            key=" " if name == "Space" else name,
            code=name,
            windowsVirtualKeyCode={"Tab": 9, "Enter": 13, "Escape": 27, "Space": 32}[
                name
            ],
            text={"Enter": "\r", "Space": " "}.get(name, "")
            if kind == "keyDown"
            else "",
        )
