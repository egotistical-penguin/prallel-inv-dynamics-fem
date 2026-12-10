"""Body と軌道設定から剛体・柔軟トルクを比較する API。"""

from .body_motion_comparison import BodyMotionComparison, compare_body_motion

__all__ = ['BodyMotionComparison', 'compare_body_motion']
