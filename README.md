# Parallel inverse dynamics with beam finite elements

Python/NumPy implementation of the nodal-force inverse dynamics framework of Isobe and Kato. It evaluates prescribed rigid motion, solves the incremental elastic equilibrium with Newmark integration, and maps nodal forces to joint efforts by virtual work. The element equations are shared by serial and branched mechanisms. Geometry and connectivity enter through the assembly and the constraints.

## Install and run

```sh
python -m pip install -e .
python -m parallel_inverse_dynamics.fem.isobe_demo
python -m unittest discover -s tests -v
```

Python 3.10+ and NumPy are required. The Choreonoid adapter uses the `cnoid` Python bindings from a Choreonoid installation. Its tests are skipped when the bindings are unavailable.

## Use a Choreonoid Body

```python
import numpy as np

from parallel_inverse_dynamics.fem import BeamSection, BodyBeam, ChoreonoidFEM

# A square tube with 20 mm outer width and 1.5 mm wall thickness, in SI units.
tube = BeamSection(
    density=2700.0,
    area=0.020**2 - 0.017**2,
    iy=(0.020**4 - 0.017**4) / 12,
    iz=(0.020**4 - 0.017**4) / 12,
    torsion_constant=0.0015 * 0.0185**3,
    young=70e9,
    shear=70e9 / (2 * (1 + 0.33)),
)
arm = ChoreonoidFEM.load('robot.body', {
    'UpperArm': BodyBeam(tube, end_link='Elbow'),
    'Forearm': BodyBeam(tube, end_link='Wrist'),
})
time = np.linspace(0.0, 1.0, 101)
q = np.zeros((len(time), len(arm.joint_names)))
result = arm.compare(time, q, q, q, static_initial=True)
print(arm.beam_lengths)
print(result.rigid.tau[0], result.flexible.tau[0])
```

Use your link names and supply joint positions, velocities, and accelerations in `arm.joint_names` order. Revolute coordinates use radians and prismatic coordinates use meters. The optional `external_wrenches` use Body link order and link-local `[moment, force]` about each link origin.

`ChoreonoidFEM` reads connectivity, joint axes and offsets, and rigid attachment mass, center of mass, and inertia from the Body. Each selected beam starts at its link origin. Omit `end_link` if the link has exactly one distinct nonzero child attachment offset. Specify `tip=(x, y, z)` in link coordinates for a free tip or a custom beam centerline. Beam properties replace the selected link's Body inertia. Use separate rigid links for attachments such as motors when their mass should be retained. The model splits beams at branch mounting points and treats offsets between a centerline station and a mount as rigid.

For prescribed rigid motion without beam properties, use `from_choreonoid_body` and `inverse_dynamics` at the package root. To supply your own mass, damping, stiffness, and internal forces, use `solve_isobe_trajectory` with an assembly callback returning `IsobeAssembly`.

## Formulation and scope

The solver uses the incremental equilibrium and deformation update in Eqs. (15)–(20) of Isobe and Kato (2007). It recovers inertial nodal loads using Eqs. (4)–(6) and projects them onto joint axes with the nodal velocity Jacobian. The standard assembly uses Euler–Bernoulli beams with consistent mass, moving element frames, and small elastic strains. The Body adapter currently supports fixed-base trees with fixed, revolute, and prismatic joints. Closed-loop constraints and unknown contact forces require a separate constraint model.

- [Isobe (2002), Deriving Inverse Dynamics for Link Mechanisms by Using Finite Element Method](https://doi.org/10.7210/jrsj.20.647)
- [Isobe and Kato (2007), Model-based Feed-forward Control of Flexible Link Systems](https://doi.org/10.7210/jrsj.25.625)
