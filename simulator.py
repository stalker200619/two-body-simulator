import argparse
import numpy as np
import matplotlib.pyplot as plt

# Units: AU, years, solar masses. Then G * M_sun = 4 * pi^2.
GM = 4 * np.pi**2


def acceleration(pos):
    """Gravitational acceleration toward the Sun at the origin."""
    r = np.linalg.norm(pos)
    return -GM * pos / r**3


def euler(pos, vel, dt, steps):
    """Explicit Euler method. Returns arrays of positions and velocities."""
    positions = [pos.copy()]
    velocities = [vel.copy()]
    for _ in range(steps):
        a = acceleration(pos)
        pos = pos + vel * dt
        vel = vel + a * dt
        positions.append(pos.copy())
        velocities.append(vel.copy())
    return np.array(positions), np.array(velocities)


def leapfrog(pos, vel, dt, steps):
    """Leapfrog (velocity Verlet) method. Returns positions and velocities."""
    positions = [pos.copy()]
    velocities = [vel.copy()]
    a = acceleration(pos)
    for _ in range(steps):
        vel_half = vel + 0.5 * a * dt
        pos = pos + vel_half * dt
        a = acceleration(pos)
        vel = vel_half + 0.5 * a * dt
        positions.append(pos.copy())
        velocities.append(vel.copy())
    return np.array(positions), np.array(velocities)
def rk4(pos, vel, dt, steps):
    """Classical 4th-order Runge-Kutta. Returns positions and velocities."""
    positions = [pos.copy()]
    velocities = [vel.copy()]
    for _ in range(steps):
        k1x = vel
        k1v = acceleration(pos)

        k2x = vel + 0.5 * dt * k1v
        k2v = acceleration(pos + 0.5 * dt * k1x)

        k3x = vel + 0.5 * dt * k2v
        k3v = acceleration(pos + 0.5 * dt * k2x)

        k4x = vel + dt * k3v
        k4v = acceleration(pos + dt * k3x)

        pos = pos + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        vel = vel + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)

        positions.append(pos.copy())
        velocities.append(vel.copy())
    return np.array(positions), np.array(velocities)
def specific_energy(positions, velocities):
    """Energy per unit mass: kinetic + potential, for every time step."""
    r = np.linalg.norm(positions, axis=1)
    v2 = np.sum(velocities**2, axis=1)
    return 0.5 * v2 - GM / r


def relative_energy_error(energy):
    """Relative change of energy compared with the initial value."""
    return (energy - energy[0]) / abs(energy[0])


def initial_conditions(eccentricity=0.0):
    """Start at aphelion-like point (1 AU) with a speed that gives the eccentricity."""
    if not 0 <= eccentricity < 1:
        raise ValueError("Eccentricity must satisfy 0 <= e < 1")
    pos = np.array([1.0, 0.0])
    speed = np.sqrt(GM * (1 - eccentricity))  # circular speed scaled by sqrt(1 - e)
    vel = np.array([0.0, speed])
    return pos, vel


def run(dt, years, eccentricity):
    steps = int(round(years / dt))
    pos0, vel0 = initial_conditions(eccentricity)
    results = {}
    for name, method in (("Euler", euler), ("Leapfrog", leapfrog), ("RK4", rk4)):
        pos, vel = method(pos0, vel0, dt, steps)
        results[name] = (pos, specific_energy(pos, vel), dt * np.arange(steps + 1))
    return results


def plot_results(results, output=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for name, (pos, energy, t) in results.items():
        ax1.plot(pos[:, 0], pos[:, 1], label=name)
        err = np.maximum(np.abs(relative_energy_error(energy)), 1e-16)
        ax2.semilogy(t, err, label=name)

    ax1.plot(0, 0, "yo", markersize=10, label="Sun")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x (AU)")
    ax1.set_ylabel("y (AU)")
    ax1.set_title("Orbit")
    ax1.legend()

    ax2.set_xlabel("Time (years)")
    ax2.set_ylabel("Relative energy error")
    ax2.set_title("Energy conservation")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {output}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Two-body simulation: Euler vs Leapfrog")
    parser.add_argument("--dt", type=float, default=0.01, help="Time step in years (default 0.01)")
    parser.add_argument("--years", type=float, default=5.0, help="Simulation length in years")
    parser.add_argument("-e", "--eccentricity", type=float, default=0.0,
                        help="Orbit eccentricity (default 0 = circular)")
    parser.add_argument("-o", "--output", help="Save the plot to a file")
    args = parser.parse_args()

    if args.dt <= 0 or args.years <= 0:
        print("Error: --dt and --years must be positive")
        return

    try:
        results = run(args.dt, args.years, args.eccentricity)
    except ValueError as e:
        print(f"Error: {e}")
        return

    for name, (_, energy, _) in results.items():
        err = relative_energy_error(energy)
        print(f"{name:<9} max relative energy error: {np.max(np.abs(err)):.2e}")

    plot_results(results, args.output)


if __name__ == "__main__":
    main()