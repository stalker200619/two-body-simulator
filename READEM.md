# Two-Body Simulator

A Python simulation of a planet orbiting the Sun, solved with two numerical methods: explicit **Euler** and **Leapfrog**. The program plots the orbit and the energy error over time, showing why Euler is a poor choice for orbital mechanics.

## Features

- Euler and Leapfrog integrators implemented from scratch with NumPy
- Orbit plot and relative energy error plot
- Adjustable time step, duration and orbit eccentricity
- Save the figure with `--output`
- Unit tests with `pytest`

## Requirements

- Python 3.8 or newer
- `numpy`, `matplotlib` (and `pytest` for tests)

```
pip install -r requirements.txt
```

## Usage

```
python simulator.py
python simulator.py --dt 0.005 --years 10
python simulator.py -e 0.3 -o result.png
python simulator.py --help
```

![Result](result.png)

## How it works

Units are AU, years and solar masses, so G·M☉ = 4π². The acceleration is

a = -GM · r / |r|³

- **Euler** updates position and velocity using only the current acceleration. It systematically adds energy, so the orbit spirals outward.
- **Leapfrog** updates velocity in two half steps around the position update. It is symplectic: the energy error stays small and oscillates instead of growing.

## Running the tests

```
pytest
```

## Possible improvements

- Add Runge-Kutta 4 (RK4) and compare it with Leapfrog
- Animate the orbit
- Extend to N bodies

## License

MIT