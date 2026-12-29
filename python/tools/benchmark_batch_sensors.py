"""Measure warmed CUDA range queries on a flat scene."""

import argparse
import statistics
import time

import kangengine as ke
import torch


def measure(label, sample, iterations):
    for _ in range(5):
        sample()
    times, allocations = [], []
    for _ in range(9):
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        start = time.perf_counter()
        for _ in range(iterations):
            sample()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3 / iterations)
        allocations.append((torch.cuda.memory_stats()["allocation.all.allocated"] - before) / iterations)
    print(f"{label:24} {statistics.median(times):8.3f} ms   "
          f"{statistics.median(allocations):5.1f} Torch CUDA allocations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=128)
    args = parser.parse_args()
    count = args.num_envs
    print(f"{torch.cuda.get_device_name()}   {count} views   96 x 54 pixels")
    terrain: ke.terrain.TerrainMesh = ke.terrain.TerrainMesh(
        [[-12, -12, 5], [12, -12, 5], [12, 12, 5], [-12, 12, 5]], [0, 1, 2, 0, 2, 3],
    )
    pos = torch.zeros((count, 3), device="cuda")
    quat = torch.zeros((count, 4), device="cuda")
    quat[:, 3] = 1
    grid: ke.geometry.RayPattern = ke.geometry.RayPattern.camera(96, 54)
    starts = pos[:, None, None]
    directions = torch.as_tensor(grid.directions, device="cuda")
    query: ke.geometry.RaycastBatch = ke.geometry.RaycastBatch(
        terrain, grid, pos, quat, fields=("distance", "points_w"),
    )

    def baseline():
        return terrain.raycast(starts, directions, max_distance=25.)

    # Identity camera poses let the baseline reuse directions without a rotation pass.
    points, distance = baseline()
    data = query.cast()
    torch.testing.assert_close(data.distance, distance)
    torch.testing.assert_close(data.points_w, points)
    del points, distance
    measure("TerrainMesh.raycast", baseline, 12)
    measure("RaycastBatch", query.cast, 12)


if __name__ == "__main__":
    main()
