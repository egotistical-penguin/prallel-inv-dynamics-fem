"""Two-node, three-dimensional Euler–Bernoulli beam elements."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BeamSection:
    """Section properties in SI units, with the beam along local +x.

    Attributes:
        density: Volumetric density.
        area: Cross-sectional area.
        iy: Area moment about the principal y axis.
        iz: Area moment about the principal z axis.
        torsion_constant: Saint-Venant torsion constant.
        young: Young's modulus.
        shear: Shear modulus.
    """

    density: float
    area: float
    iy: float
    iz: float
    torsion_constant: float
    young: float
    shear: float

    def __post_init__(self):
        values = np.asarray((self.density, self.area, self.iy, self.iz,
                             self.torsion_constant, self.young, self.shear))
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError('beam section properties must be finite and positive')

    @property
    def line_inertia(self):
        """Mass and principal rotary inertias per unit length."""
        return self.density * np.array([self.area, self.iy + self.iz, self.iy, self.iz])


_GAUSS_POINTS, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(4)
_XI = (_GAUSS_POINTS + 1) / 2


def _beam_frame(vector, transverse_axis):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 0:
        raise ValueError('beam length must be finite and positive')
    x = vector / length
    reference = np.eye(3)[np.argmin(np.abs(x))] if transverse_axis is None else transverse_axis
    z = np.cross(x, reference)
    norm = np.linalg.norm(z)
    if norm <= 1e-12 * max(1., np.linalg.norm(reference)):
        raise ValueError('transverse axis must have a component perpendicular to the beam')
    z /= norm
    return np.column_stack((x, np.cross(z, x), z)), length


def _interpolation(length):
    if not np.isfinite(length) or length <= 0:
        raise ValueError('beam length must be finite and positive')
    s = _XI
    # Value, first derivative, and second derivative of cubic Hermite modes.
    h = np.array([1 - 3*s**2 + 2*s**3, length*(s - 2*s**2 + s**3),
                  3*s**2 - 2*s**3, length*(-s**2 + s**3)]).T
    dh = np.array([(-6*s + 6*s**2)/length, 1 - 4*s + 3*s**2,
                   (6*s - 6*s**2)/length, -2*s + 3*s**2]).T
    ddh = np.array([(-6 + 12*s)/length**2, (-4 + 6*s)/length,
                    (6 - 12*s)/length**2, (-2 + 6*s)/length]).T
    shape = np.zeros((len(s), 6, 12))
    strain = np.zeros((len(s), 4, 12))
    for component, strain_component in ((0, 0), (3, 1)):
        shape[:, component, [component, 6 + component]] = np.column_stack((1 - s, s))
        strain[:, strain_component, [component, 6 + component]] = [-1/length, 1/length]
    shape[:, 1, [1, 5, 7, 11]] = h
    shape[:, 5, [1, 5, 7, 11]] = dh
    strain[:, 3, [1, 5, 7, 11]] = ddh
    signs = np.array([1, -1, 1, -1])  # theta_y = -d(u_z)/dx
    shape[:, 2, [2, 4, 8, 10]] = signs * h
    shape[:, 4, [2, 4, 8, 10]] = -signs * dh
    strain[:, 2, [2, 4, 8, 10]] = -signs * ddh
    return shape, strain, _GAUSS_WEIGHTS * length / 2


def beam_matrices(length: float, section: BeamSection) -> tuple[np.ndarray, np.ndarray]:
    """Assemble a two-node beam in its local frame.

    Args:
        length: Positive beam length in meters.
        section: Section and material properties.

    Returns:
        Consistent mass and stiffness matrices, with translation before
        rotation at each of the two nodes.
    """
    shape, strain, weights = _interpolation(length)
    mass, ixx, iyy, izz = section.line_inertia
    inertia = np.array([mass, mass, mass, ixx, iyy, izz])
    stiffness = np.array([section.young * section.area, section.shear * section.torsion_constant,
                          section.young * section.iy, section.young * section.iz])
    return (np.einsum('g,gki,k,gkj->ij', weights, shape, inertia, shape),
            np.einsum('g,gki,k,gkj->ij', weights, strain, stiffness, strain))
