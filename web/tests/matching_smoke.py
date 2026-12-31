"""Compare WASM selection and root alignment against the Python gallery controller."""

import argparse
import sys
from functools import partial
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
from smoke import main

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/examples/animation")
)
import motion_matching_gallery as gallery
from kangengine.animation.matching import make_walking_query


def advance(page, ticks):
    # Step independently of display rate and compare every selected frame.
    response = page.call(
        "Runtime.evaluate",
        expression="""(async ticks => {
            const rows = [];
            for (let i = 0; i < ticks; ++i) {
                const before = viewer.matching.steps;
                Module._viewer_playback(2, 0);
                while (viewer.matching.steps === before) {
                    if (viewer.error) throw Error(viewer.error);
                    await new Promise(requestAnimationFrame);
                }
                rows.push(viewer.matching);
            }
            return rows;
        })("""
        + str(ticks)
        + ")",
        awaitPromise=True,
        returnByValue=True,
    )
    assert "exceptionDetails" not in response, response
    return response["result"]["value"]


def validate(page, output, url):
    page.call("Page.enable")
    page.call("Runtime.enable")
    page.call("Page.navigate", url=urljoin(url, "demos/viewer/?gallery=matching&ui=0"))
    mapper, clips = gallery.make_clips()
    database = gallery.database(mapper, clips)
    app = gallery.Viewer(database, argparse.Namespace())
    controller = app.controller
    page.wait("window.viewer?.matching?.steps > 0")
    page.evaluate("Module._viewer_playback(3, 0)")
    page.wait("viewer.matching.steps === 0")
    assert page.evaluate("viewer.matching.candidates") == database.num_frames

    facing = 0
    costs = []
    for dx, dy, run in [(1, 0, 0), (1, 0, 1), (0, 1, 0), (0, -1, 0), (0, 0, 0)]:
        speed = app.run_speed if run else app.walk_speed
        x, y = dx * speed, dy * speed
        if x or y:
            facing = np.arctan2(y, x)
        page.evaluate(f"Module._viewer_matching_move({dx}, {-dy}, {run})")
        query = partial(
            make_walking_query,
            desired_velocity=(x, y, 0),
            facing_angle=facing,
            half_life=app.trajectory_half_life,
        )
        # Collect short batches to stay within the browser command timeout.
        for _ in range(3):
            rows = advance(page, 36)
            assert len(rows) == 36
            for actual in rows:
                previous = controller.last_match
                controller.step_with_query(dt=1 / 60, query_provider=query)
                expected = controller.last_match
                assert actual["motion"] == expected.motion_index, (actual, expected)
                assert actual["frame"] == expected.frame_index, (actual, expected)
                if expected is not previous:
                    costs.append(abs(actual["cost"] - expected.cost))
                np.testing.assert_allclose(
                    [actual["x"], actual["y"]],
                    controller.reference_position[:2],
                    atol=1e-4,
                )
    # The exported features and reference tracks use float32.
    assert max(costs) < 0.001, max(costs)
    assert not page.errors, page.errors
    return {"searches": len(costs), "max_cost_error": max(costs)}


if __name__ == "__main__":
    main(validate, "matching-smoke", default_build="build/web")
