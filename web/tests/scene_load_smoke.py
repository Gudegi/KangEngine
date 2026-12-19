"""Measure a bounded ten-minute, four-client CPU scene stream with resource churn."""

import json
import os
import struct
import subprocess
import threading
import time

import kangengine as ke
import numpy as np
from kangengine.render._scene_packet import HEADER, encode_packet
from scene_input_smoke import main as run_browser
from websockets.sync.client import connect

GPU_TIMING = """
window.gpuPassSamples = [];
window.gpuTimingAvailable = false;
const originalRequest = GPUAdapter.prototype.requestDevice;
GPUAdapter.prototype.requestDevice = async function(desc = {}) {
    const available = this.features.has('timestamp-query');
    if (available) desc = {...desc, requiredFeatures: [...(desc.requiredFeatures || []), 'timestamp-query']};
    const device = await originalRequest.call(this, desc);
    gpuTimingAvailable = available;
    if (!available) return device;
    const originalEncoder = device.createCommandEncoder.bind(device);
    const originalSubmit = device.queue.submit.bind(device.queue);
    const pending = new Map();
    device.createCommandEncoder = function(desc) {
        const encoder = originalEncoder(desc);
        const queries = device.createQuerySet({type: 'timestamp', count: 128});
        const begin = encoder.beginRenderPass.bind(encoder);
        const finish = encoder.finish.bind(encoder);
        let count = 0;
        encoder.beginRenderPass = function(desc) {
            if (count < 128) {
                desc = {...desc, timestampWrites: {querySet: queries,
                    beginningOfPassWriteIndex: count++, endOfPassWriteIndex: count++}};
            }
            return begin(desc);
        };
        encoder.finish = function(desc) {
            if (!count) { queries.destroy(); return finish(desc); }
            const size = count * 8;
            const resolved = device.createBuffer({size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
            const readback = device.createBuffer({size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
            encoder.resolveQuerySet(queries, 0, count, resolved, 0);
            encoder.copyBufferToBuffer(resolved, 0, readback, 0, size);
            const buffer = finish(desc);
            pending.set(buffer, {queries, resolved, readback});
            return buffer;
        };
        return encoder;
    };
    device.queue.submit = function(buffers) {
        originalSubmit(buffers);
        for (const buffer of buffers) {
            const data = pending.get(buffer);
            if (!data) continue;
            pending.delete(buffer);
            data.readback.mapAsync(GPUMapMode.READ).then(() => {
                const times = new BigUint64Array(data.readback.getMappedRange());
                let elapsed = 0;
                for (let i = 0; i < times.length; i += 2) elapsed += Number(times[i + 1] - times[i]) / 1e6;
                if (gpuPassSamples.length < 40000) gpuPassSamples.push(elapsed);
                data.readback.unmap();
            }).finally(() => { data.readback.destroy(); data.resolved.destroy(); data.queries.destroy(); });
        }
    };
    return device;
};
"""


def validate(app, page, root, output, build):
    server = app._scene_stream.server
    material = app.create_pbr_material()
    mesh = ke.geometry.create_cube_data(0.15)
    batch = app.scene.add_mesh(
        "/instances",
        mesh,
        material,
        transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
    )
    transforms = np.tile(np.eye(4, dtype=np.float32), (1000, 1, 1))
    transforms[:, 3, 0] = (np.arange(1000) % 40 - 20) * 0.18
    transforms[:, 3, 1] = (np.arange(1000) // 40 - 12) * 0.18
    system = app.get_scene_render_system()
    system.update_instances(batch.component, transforms)
    app.draw_frame()
    full_bytes = len(encode_packet(server.snapshot))
    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call("Page.addScriptToEvaluateOnNewDocument", source=GPU_TIMING)
    page.call("Page.navigate", url=f"http://127.0.0.1:{server.port}/?stream=ws&ui=0")
    page.wait("window.viewer?.frames > 5")
    stop = threading.Event()
    failures, received = [], [0, 0, 0]

    def consumer(idx, delay):
        try:
            with connect(f"ws://127.0.0.1:{server.port}/ws", proxy=None) as socket:
                while not stop.is_set():
                    try:
                        packet = socket.recv(timeout=1)
                    except TimeoutError:
                        continue
                    received[idx] += len(packet)
                    stop.wait(delay)
                    socket.send(struct.pack("<Q", HEADER.unpack_from(packet)[3]))
        except Exception as error:  # noqa: BLE001 - propagate any worker failure to the test thread
            if not stop.is_set():
                failures.append(str(error))

    threads = [
        threading.Thread(target=consumer, args=(i, delay), daemon=True)
        for i, delay in enumerate((0, 0.02, 0.2))
    ]
    for thread in threads:
        thread.start()
    draw_ms, encode_ms, packet_bytes, samples = [], [], [], []
    start = time.monotonic()
    frame = 0
    churn = None
    try:
        while time.monotonic() - start < 600:
            tick = time.perf_counter()
            previous = server.snapshot
            transforms[:, 3, 2] = np.sin(frame / 60) * 0.2
            system.update_instances(batch.component, transforms)
            if frame % 30 == 0:
                if churn is not None:
                    churn.remove()
                    churn = None
                else:
                    churn = app.scene.add_mesh("/churn", mesh, material)
            before = time.perf_counter()
            app.draw_frame()
            draw_ms.append((time.perf_counter() - before) * 1000)
            before = time.perf_counter()
            packet = encode_packet(server.snapshot, previous)
            encode_ms.append((time.perf_counter() - before) * 1000)
            packet_bytes.append(len(packet))
            assert len(server.snapshot.meshes) <= 1
            if frame % 300 == 0:
                assert not page.errors and not failures, (page.errors, failures)
                rss = int(
                    subprocess.check_output(
                        ["ps", "-o", "rss=", "-p", str(os.getpid())]
                    ).strip()
                )
                sample = {
                    "seconds": round(time.monotonic() - start, 2),
                    "server_rss_kib": rss,
                    "browser": page.evaluate(
                        "({frames: viewer.frames, heap: Module.HEAPU8.length, objects: viewer.objects, batches: viewer.batches, error: viewer.error})"
                    ),
                }
                samples.append(sample)
                (output / "progress.json").write_text(json.dumps(sample, indent=2))
            frame += 1
            time.sleep(max(0, 1 / 60 - (time.perf_counter() - tick)))
        page.wait(f"viewer.sequence === '{server.snapshot.sequence}'")
        assert not page.errors and not failures, (page.errors, failures)
        gpu = page.evaluate("gpuPassSamples")

        def stats(values):
            return dict(
                zip(
                    ("p50", "p95", "max"),
                    map(float, np.percentile(values, [50, 95, 100])),
                )
            )

        return {
            "seconds": time.monotonic() - start,
            "frames": frame,
            "instances": 1000,
            "clients": 4,
            "full_bytes": full_bytes,
            "delta_bytes": stats(packet_bytes),
            "server_draw_ms": stats(draw_ms),
            "additional_encode_ms": stats(encode_ms),
            "client_received_bytes": received,
            "gpu_timing_available": page.evaluate("gpuTimingAvailable"),
            "gpu_render_pass_sum_ms_per_command_buffer": stats(gpu) if gpu else None,
            "gpu_samples": len(gpu),
            "samples": samples,
            "adapter": page.evaluate("viewer.adapter"),
        }
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=2)


if __name__ == "__main__":
    run_browser(validate, "load-smoke")
