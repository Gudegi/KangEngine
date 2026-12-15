"""Run the renderer-free PhysicsWorld executable inside Chrome."""

from smoke import main


def validate(page, output, url):
    page.call("Runtime.enable")
    page.call("Page.enable")
    (output / "step.html").write_text("""<!doctype html><title>PhysicsWorld</title>
        <script>
          window.lines = [];
          window.Module = { print: text => lines.push(text),
                            onAbort: text => { throw new Error(text); } };
        </script><script src="../physx_step.js"></script>""")
    page.call(
        "Page.navigate", url=url.replace("index.html", output.name + "/step.html")
    )
    page.wait("window.lines?.includes('PASS: PhysX CPU world recreated')")
    lines = page.evaluate("lines")
    assert len([line for line in lines if "steps=600" in line]) == 2
    assert not page.errors, page.errors
    return {"physics": lines}


if __name__ == "__main__":
    main(validate, "physx-step-smoke")
