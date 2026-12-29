from types import SimpleNamespace

import pytest
import torch

from kangengine.sim.sensor import ContactSensor, ContactSensorData


def sensor_with_maps(maps, body_ids):
    sensor = ContactSensor.__new__(ContactSensor)
    sensor._kind = 1
    sensor.obj_id = 0
    sensor.env_ids = tuple(range(len(maps)))
    sensor.body_ids = body_ids
    sensor.world = SimpleNamespace(
        articulations={
            (i, 0): SimpleNamespace(
                articulation=SimpleNamespace(get_link_indices=lambda m=m: m)
            )
            for i, m in enumerate(maps)
        }
    )
    return sensor


def test_public_body_order_maps_to_internal_physx_links():
    sensor = sensor_with_maps([(0, 3, 1, 2)] * 2, (2, 1))
    assert sensor._gpu_body_ids() == (1, 3)


def test_inconsistent_environment_maps_are_rejected():
    sensor = sensor_with_maps([(0, 2, 1), (0, 1, 2)], (1,))
    with pytest.raises(RuntimeError, match="maps differ"):
        sensor._gpu_body_ids()


def test_rigid_body_ids_are_not_remapped():
    sensor = sensor_with_maps([], (0,))
    sensor._kind = 0
    assert sensor._gpu_body_ids() == (0,)


def contact_data(friction_impulse=None):
    return ContactSensorData(
        contact_count=torch.ones((1, 1), dtype=torch.int32),
        in_contact=torch.ones((1, 1), dtype=torch.bool),
        normal_impulse=torch.tensor([[[0., 0., 2.]]]),
        sim_dt=0.5,
        friction_impulse=friction_impulse,
    )


def test_normal_only_data_cannot_report_a_resultant_force():
    data = contact_data()
    assert data.normal_force[0, 0, 2] == 4.
    assert data.total_impulse is None
    assert data.total_force is None
    with pytest.raises(RuntimeError, match="friction"):
        _ = data.net_impulse
    with pytest.raises(RuntimeError, match="friction"):
        _ = data.net_force


def test_contact_sensor_sums_impulses_without_mutating_components():
    sensor = ContactSensor.__new__(ContactSensor)
    sensor._data = contact_data(torch.tensor([[[-1., 0., 0.]]]))
    with torch.inference_mode():
        impulse = sensor.net_impulse
        force = sensor.net_force
    assert sensor.normal_impulse is sensor.data.normal_impulse
    assert impulse is sensor.net_impulse is sensor.data.total_impulse
    assert force is sensor.net_force is sensor.data.total_force
    torch.testing.assert_close(impulse, torch.tensor([[[-1., 0., 2.]]]))
    torch.testing.assert_close(force, torch.tensor([[[-2., 0., 4.]]]))
    torch.testing.assert_close(sensor.data.normal_force, torch.tensor([[[0., 0., 4.]]]))
    torch.testing.assert_close(sensor.data.friction_force, torch.tensor([[[-2., 0., 0.]]]))

    sensor.friction_impulse.zero_()
    sensor.data._refresh_totals()
    torch.testing.assert_close(impulse, sensor.normal_impulse)
    torch.testing.assert_close(force, sensor.data.normal_force)


def test_force_only_reads_reuse_one_output_until_impulse_is_requested():
    friction = torch.tensor([[[-1., 0., 0.]]])
    data = contact_data(friction)
    with torch.inference_mode():
        force = data.net_force
    friction.mul_(0.5)
    data._refresh_totals()
    assert data._net_impulse is None
    assert force is data.total_force
    torch.testing.assert_close(force, torch.tensor([[[-1., 0., 4.]]]))
    impulse = data.net_impulse
    torch.testing.assert_close(impulse, force * data.sim_dt)
    assert impulse.data_ptr() != force.data_ptr()
