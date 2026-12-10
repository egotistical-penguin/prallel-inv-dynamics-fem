"""Choreonoid Body のリンクと関節を剛体計算用に変換する。"""

from .rigid_link_model import Link, Model


def from_choreonoid_body(body) -> Model:
    """Choreonoid の根リンクを基底とする剛体モデルを作る。

    Args:
        body: 読み込み済みの ``cnoid.Body.Body`` モデル。

    Returns:
        Body のリンク順のモデル。関節順は ``joint_names`` で確認できる。

    Raises:
        ValueError: Body に未対応の関節または追加拘束がある。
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
