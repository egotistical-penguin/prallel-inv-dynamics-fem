"""材質・中空断面の JSON を、Body のはり設定に変換する。"""

import json
from pathlib import Path

import numpy as np

from ..fem.beam_element import BeamSection
from ..fem.choreonoid_fem_model import BodyBeam


def read_beam_config(path):
    """材質・角パイプ断面・減衰を JSON から読み込む。

    Args:
        path: 材質と断面を設定する JSON ファイル。

    Returns:
        リンク名から BodyBeam への辞書と、Rayleigh 減衰係数 (質量項 [1/s]、剛性項 [s])。

    Raises:
        ValueError: 肉厚、部材寸法、ポアソン比などの設定が不正。
    """
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'materials' in config:
        materials_config = config['materials']
        default_material = None
    else:
        materials_config = {'default': config['material']}
        default_material = 'default'
    materials = {}
    for name, material in materials_config.items():
        density, young, poisson = (float(material[key]) for key in ('density_kg_m3', 'young_pa', 'poisson'))
        if not np.isfinite([density, young, poisson]).all() or density <= 0. or young <= 0. or not -1. < poisson < 0.5:
            raise ValueError(f'{name}: 密度・ヤング率は正、ポアソン比は -1 < ν < 0.5 としてください。')
        materials[name] = density, young, young / (2 * (1 + poisson))
    sections = {}
    for name, geometry in config['sections'].items():
        outer = float(geometry['outer_mm']) / 1000.
        wall = float(geometry['wall_mm']) / 1000.
        if not 0. < 2 * wall < outer or not np.isfinite([outer, wall]).all():
            raise ValueError(f'{name}: 正方形中空断面は 0 < 2×肉厚 < 外寸 としてください。')
        inner = outer - 2 * wall
        second = (outer**4 - inner**4) / 12.
        sections[name] = outer**2 - inner**2, second, wall * (outer - wall)**3
    beams = {}
    for name, item in config['beams'].items():
        material_name = item.get('material', default_material)
        if material_name not in materials or item.get('section') not in sections:
            raise ValueError(f'{name}: 定義済みの材質名と断面名を指定してください。')
        density, young, shear = materials[material_name]
        area, second, torsion = sections[item['section']]
        section = BeamSection(density, area, second, second, torsion, young, shear)
        beams[name] = BodyBeam(section, end_link=item.get('end_link'), tip=item.get('tip'))
    damping = config['rayleigh']
    return beams, (float(damping['mass_per_s']), float(damping['stiffness_s']))
