"""Compare Python example viewports to the live WASM gallery at fixed steps."""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
from gallery_posters import GALLERY, configure, open_example
from PIL import Image
from smoke import main

EXAMPLES = Path(__file__).resolve().parents[2] / "python/examples"
# Count native fixed updates rather than assuming the PhysX substep ratio.
UPDATES = {"drop": 15, "multi": 90, "robot": 30}


def native(name, output):
    sys.path[:0] = [str(EXAMPLES), str(EXAMPLES / "animation")]
    import kangengine as ke

    module = importlib.import_module(Path(GALLERY[name]["source"]).stem)
    if name == "robot":

        class G1(module.MjcfDofControlApp):
            fixed_base = True

        from motion_matching_g1 import DEFAULT_CHARACTER

        app = G1(DEFAULT_CHARACTER)
    elif name == "matching":
        import motion_matching_gallery as generated

        mapper, clips = generated.make_clips()
        app = module.Viewer(generated.database(mapper, clips), argparse.Namespace())
    elif name == "character":
        app = module.MotionViewer(
            module.default_char_file(), module.default_motion_file()
        )
    elif name == "multi":
        args = module.parse_args([])
        app = module.MultiEnvSimWorldApp(args.num_envs, args.friction_switch_time)
    else:
        cls = {
            "hierarchy": "MyApp",
            "materials": "PBRViewer",
            "lighting": "PBRStudioViewer",
            "drop": "MinimalSimWorldApp",
        }
        app = getattr(module, cls[name])()
    axis = ke.UpAxis.Y if name == "hierarchy" else ke.UpAxis.Z
    app.initialize(width=800, height=450, up_axis=axis, headless=True, hide_ui=True)
    try:
        app.setup()
        if name in UPDATES:
            update = app.fixed_update
            app.fixed_update = lambda dt: None
        if name in ("matching", "character"):
            app.playback_controller.playing = False
        steps = [0]
        if name in UPDATES:
            steps.append(UPDATES[name] * int(app.timing.decimation))
        elif name == "character":
            steps.append(min(132, len(app.root_pos) - 1))
        for step in steps:
            if step and name == "character":
                app._apply_frame(step)
            elif step:
                for _ in range(UPDATES[name]):
                    update(app.timing.fixed_dt)
            app.draw_frame()
            Image.fromarray(app.read_rgb_pixels()).save(
                output / f"{name}-{step}-python.png"
            )
    finally:
        app.close()


def advance(page, name, step):
    if name == "character":
        page.evaluate(f"Module._viewer_playback(2,{step})")
        page.wait(f"viewer.walk.frame === {step}")
    else:
        page.evaluate(f"""(function tick() {{
            if (viewer.physics.steps < {step}) {{
                Module._viewer_physics_control(2);
                requestAnimationFrame(tick);
            }}
        }})()""")
        page.wait(f"viewer.physics.steps === {step}", timeout=25)
    page.wait(f"viewer.frames > {page.evaluate('viewer.frames') + 3}")


def compare(page, output, url):
    configure(page)
    rows = []
    errors = {}
    differences = {}
    for name, demo in GALLERY.items():
        # Each process owns a separate native App and PhysX foundation.
        subprocess.run(
            [sys.executable, __file__, "--native", name, str(output)], check=True
        )
        open_example(page, name, url)
        steps = [0]
        if name in UPDATES:
            steps.append(UPDATES[name] * page.evaluate("viewer.config.substeps"))
        elif name == "character":
            steps.append(min(132, page.evaluate("viewer.walk.count") - 1))
        for step in steps:
            if step:
                advance(page, name, step)
            key = f"{name}-{step}"
            actual = page.screenshot(output / f"{key}-wasm.png")
            expected = Image.open(output / f"{key}-python.png")
            delta = np.abs(
                np.asarray(actual, dtype=float) - np.asarray(expected, dtype=float)
            )
            error = errors[key] = round(float(delta.mean()), 4)
            changed = differences[key] = float(np.mean(delta.max(axis=2) > 10))
            print(key, error, changed, flush=True)
            label = "Frame" if name == "character" else "Step"
            rows.append(f"""<section><h2>{demo["source"]}</h2>
            <p>{label} {step} · Mean absolute RGB error {error} / 255 ·
            {changed:.3%} of pixels differ by more than 10 in any channel</p>
            <div><figure><figcaption>Python · OpenGL</figcaption><img src="{key}-python.png" alt="Python {key}"></figure>
            <figure><figcaption>WASM · WebGPU</figcaption><img src="{key}-wasm.png" alt="WebGPU {key}"></figure></div></section>""")
    (output / "index.html").write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>KangEngine gallery comparison</title><style>
    body{margin:3vw auto;padding:0 2vw;max-width:1620px;background:#101816;color:#eef6f1;font:16px system-ui}
    h2{margin-bottom:0;font-size:1.15rem;overflow-wrap:anywhere}p{color:#b2c5be}section{padding:1rem 0 2rem;border-top:1px solid #39534a}
    div{display:grid;grid-template-columns:1fr 1fr;gap:1rem}figure{margin:0}figcaption{margin-bottom:.45rem;color:#7be4b8}
    img{width:100%;height:auto}@media(max-width:700px){div{grid-template-columns:1fr}}
    </style><h1>KangEngine 0.5.0 · Gallery comparison</h1>
    <p>800 × 450 viewports, without desktop panels or browser controls.
    Both G1 motion matching runs use the same generated motion library.</p>"""
        + "".join(rows)
        + "</html>"
    )
    assert max(errors.values()) < 1.0, errors
    assert max(differences.values()) < 0.015, differences
    assert not page.errors, page.errors
    return errors


if __name__ == "__main__":
    if sys.argv[1:2] == ["--native"]:
        native(sys.argv[2], Path(sys.argv[3]))
    else:
        main(compare, "gallery-parity", default_build="build/web")
