"""Convert a Choreonoid Body using its rigid links and joint metadata."""

from .model import Link, Model


def from_choreonoid_body(body) -> Model:
    """Build a rigid model with the Choreonoid root as its input base frame.

    Args:
        body: Loaded ``cnoid.Body.Body`` model.

    Returns:
        Model in Body link order, with joint names available on the result.

    Raises:
        ValueError: The Body uses an unsupported joint or extra constraint.
    """
    if body.numExtraJoints:
        raise ValueError('Choreonoid extra-joint constraints are unsupported')

    links = []
    indices = {link.index: index for index, link in enumerate(body.links)}
    for link in body.links:
        parent = link.parent
        kind = link.jointType
        if parent is None and kind in (link.FixedJoint, link.FreeJoint):
            links.append(Link(link.name, -1, link.mass, link.centerOfMass, link.I))
            continue
        joint_types = {
            link.FixedJoint: 'fixed', link.RevoluteJoint: 'revolute', link.PrismaticJoint: 'prismatic',
        }
        if parent is None or kind not in joint_types:
            raise ValueError(f'{link.name}: unsupported Choreonoid joint {link.jointTypeString}')
        joint = joint_types[kind]
        links.append(Link(
            link.name, indices[parent.index], link.mass, link.centerOfMass, link.I,
            joint=joint, axis=link.jointAxis, translation=link.offsetTranslation,
            rotation=link.offsetRotation, armature=0.0 if joint == 'fixed' else link.Jm2,
        ))
    return Model(links)
