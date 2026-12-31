"""Check the articulation smoke's pass criteria independently of CUDA availability."""

from pathlib import Path
import runpy

import pytest
import torch


@pytest.fixture(scope="module")
def smoke():
    return runpy.run_path(
        str(
            Path(__file__).parents[2]
            / "examples/smoke/sim/kangsimworld_gpu_articulation_control_smoke.py"
        )
    )


def test_target_echo_checks_every_dof(smoke):
    check = smoke["check_target_echo"]
    target = torch.tensor([0.1, 0.2])
    assert check(target.clone(), target) == 0
    with pytest.raises(AssertionError, match="shape"):
        check(target[:1], target)
    for invalid in (0.3, float("nan"), float("inf")):
        with pytest.raises(AssertionError, match="echo error"):
            check(torch.tensor([0.1, invalid]), target)


def test_non_finite_samples_fail_even_outside_last_window(smoke):
    samples = list(torch.arange(70, dtype=torch.float32).reshape(-1, 1))
    targets = list(samples)
    samples[2] = torch.tensor([float("nan")])
    with pytest.raises(AssertionError, match="non-finite"):
        smoke["summarize"]("PD", samples, targets)


def test_kw5_cpu_drive(smoke):
    result = smoke["run_cpu_pos"](steps=60, kp=60, kd=6)
    assert result["last_motion"] > 1e-5
