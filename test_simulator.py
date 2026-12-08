import numpy as np
import pytest
from simulator import (
    GM,
    acceleration,
    euler,
    leapfrog,
    rk4,
    specific_energy,
    relative_energy_error,
    initial_conditions,
)

def test_acceleration_points_to_sun():
    a = acceleration(np.array([1.0, 0.0]))
    assert a[0] < 0
    assert a[1] == pytest.approx(0.0)


def test_acceleration_magnitude_at_1_au():
    a = acceleration(np.array([1.0, 0.0]))
    assert np.linalg.norm(a) == pytest.approx(GM)


def test_output_shapes():
    pos0, vel0 = initial_conditions()
    pos, vel = leapfrog(pos0, vel0, 0.01, 100)
    assert pos.shape == (101, 2)
    assert vel.shape == (101, 2)


def test_leapfrog_returns_near_start_after_one_year():
    pos0, vel0 = initial_conditions()
    pos, _ = leapfrog(pos0, vel0, 0.001, 1000)
    assert np.allclose(pos[-1], pos0, atol=1e-2)


def test_leapfrog_conserves_energy_better_than_euler():
    pos0, vel0 = initial_conditions()
    steps = 500
    pe, ve = euler(pos0, vel0, 0.01, steps)
    pl, vl = leapfrog(pos0, vel0, 0.01, steps)
    err_euler = np.max(np.abs(relative_energy_error(specific_energy(pe, ve))))
    err_leap = np.max(np.abs(relative_energy_error(specific_energy(pl, vl))))
    assert err_leap < err_euler


def test_euler_gains_energy_on_circular_orbit():
    pos0, vel0 = initial_conditions()
    pos, vel = euler(pos0, vel0, 0.01, 500)
    energy = specific_energy(pos, vel)
    assert energy[-1] > energy[0]


def test_invalid_eccentricity():
    with pytest.raises(ValueError):
        initial_conditions(1.5)
def test_rk4_output_shapes():
    pos0, vel0 = initial_conditions()
    pos, vel = rk4(pos0, vel0, 0.01, 100)
    assert pos.shape == (101, 2)
    assert vel.shape == (101, 2)


def test_rk4_more_accurate_than_euler():
    pos0, vel0 = initial_conditions()
    pe, ve = euler(pos0, vel0, 0.01, 500)
    pr, vr = rk4(pos0, vel0, 0.01, 500)
    err_euler = np.max(np.abs(relative_energy_error(specific_energy(pe, ve))))
    err_rk4 = np.max(np.abs(relative_energy_error(specific_energy(pr, vr))))
    assert err_rk4 < err_euler


def test_rk4_returns_near_start_after_one_year():
    pos0, vel0 = initial_conditions()
    pos, _ = rk4(pos0, vel0, 0.01, 100)
    assert np.allclose(pos[-1], pos0, atol=1e-3)