# Tennis AI - Simulation & Decision Engine

A physics-based tennis simulation engine that models court geometry, player movement, ball trajectories, shot evaluation, and rally simulation.

## Features

- **Court Model**: ITF-regulation court with singles/doubles dimensions, service boxes, net height interpolation, and support for hard/clay/grass surfaces
- **Player Model**: Position, movement with acceleration/deceleration, racket reach, lunge reach, and recovery time after shots
- **Ball Physics**: 3D trajectory with gravity, air drag, bounce (coefficient of restitution per surface), and net collision detection
- **Shot Representation**: Convert target position + speed + launch angle into velocity vectors; automatic launch angle estimation via simulation search
- **Simulation Engine**: Evaluate shot effectiveness, find optimal shots, simulate full rallies with alternating players
- **Visualization**: 2D top-down and 3D matplotlib views of court, players, trajectories, and shot analysis

## Installation

```bash
pip install -e .
```

For development:
```bash
pip install -e ".[dev]"
```

## Quick Start

```python
from tennis_ai.court import Court, Point2D, Point3D
from tennis_ai.ball import BallState, simulate_trajectory
from tennis_ai.shot import compute_velocity_vector, estimate_launch_angle
import math

# Create a hard court
court = Court()

# Set up a shot from near baseline to far corner
origin = Point3D(0.0, -11.0, 1.0)
target = Point2D(3.5, 10.0)
speed = 30.0  # m/s

# Find the optimal launch angle
angle = estimate_launch_angle(origin, target, speed, court)

# Compute velocity and simulate
velocity = compute_velocity_vector(origin, target, speed, angle)
ball = BallState(position=origin, velocity=velocity)
result = simulate_trajectory(ball, court)

print(f"Outcome: {result.outcome.value}")
print(f"Landing: {result.landing_position}")
print(f"Net clearance: {result.net_clearance:.3f}m")
```

## Running the Demo

```bash
python examples/demo.py
```

This generates PNG visualizations showing:
1. Court with player positions
2. Single shot trajectory (2D and 3D)
3. Multiple shot comparison
4. Best shot finder
5. Rally simulation
6. Surface comparison (hard/clay/grass)

## Running Tests

```bash
pytest
```

## Project Structure

```
tennis_ai/
  __init__.py
  court.py          # Court geometry, dimensions, surface properties
  player.py         # Player model with movement and reach
  ball.py           # Ball physics, trajectory simulation
  shot.py           # Shot parameters, velocity computation, angle estimation
  simulation.py     # Rally simulation, shot evaluation, best shot finder
  visualization.py  # Matplotlib 2D/3D court and trajectory rendering
tests/
  test_court.py
  test_player.py
  test_ball.py
  test_shot.py
  test_simulation.py
examples/
  demo.py           # Comprehensive demo with visualizations
```

## Coordinate System

- Origin at center of net line
- X-axis: across width (positive = right facing from near baseline)
- Y-axis: along length (positive = far side)
- Z-axis: upward

## Future Extensions

- Spin physics (topspin, backspin, sidespin via Magnus effect)
- AI shot selection optimization (reinforcement learning)
- Serve modeling with toss mechanics
- Pygame real-time visualization
- Match simulation with scoring
