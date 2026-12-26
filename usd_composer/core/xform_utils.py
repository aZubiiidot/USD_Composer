"""
Shared OpenUSD row-vector matrix & Euler rotation utilities matching Houdini Solaris Transform LOP.
"""

from typing import Sequence
from pxr import Gf


def _get_rotation_from_euler(rx: float, ry: float, rz: float, rot_order: str = "Rx Ry Rz") -> Gf.Matrix4d:
    """Build a 4x4 rotation matrix given Euler angles in degrees and rotation order.
    OpenUSD row-vector convention: p' = p * M.
    For 'Rx Ry Rz', p' = p * Rx * Ry * Rz.
    """
    mx = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), float(rx)))
    my = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), float(ry)))
    mz = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), float(rz)))

    order = rot_order.strip()
    if order == "Rx Rz Ry":
        return mx * mz * my
    elif order == "Ry Rx Rz":
        return my * mx * mz
    elif order == "Ry Rz Rx":
        return my * mz * mx
    elif order == "Rz Rx Ry":
        return mz * mx * my
    elif order == "Rz Ry Rx":
        return mz * my * mx
    else:  # default "Rx Ry Rz"
        return mx * my * mz


def build_houdini_transform_matrix(
    translate: Sequence[float] = (0.0, 0.0, 0.0),
    rotate: Sequence[float] = (0.0, 0.0, 0.0),
    scale: Sequence[float] = (1.0, 1.0, 1.0),
    shear: Sequence[float] = (0.0, 0.0, 0.0),
    uniform_scale: float = 1.0,
    pivot_translate: Sequence[float] = (0.0, 0.0, 0.0),
    pivot_rotate: Sequence[float] = (0.0, 0.0, 0.0),
    xform_order: str = "Scale Rot Trans",
    rot_order: str = "Rx Ry Rz",
) -> Gf.Matrix4d:
    """Calculate the 4x4 transformation matrix matching Houdini Solaris Transform LOP.

    In OpenUSD row-vector convention (p' = p * M):
    M = inv(PT) * inv(PR) * (Local_SRT) * PR * PT

    where Local_SRT combines Scale, Shear, Rotate, and Translate according to xform_order.
    """
    sx = float(scale[0]) * float(uniform_scale)
    sy = float(scale[1]) * float(uniform_scale)
    sz = float(scale[2]) * float(uniform_scale)
    m_scale = Gf.Matrix4d().SetScale(Gf.Vec3d(sx, sy, sz))

    m_shear = Gf.Matrix4d(1.0)
    sh = list(shear) if shear else [0.0, 0.0, 0.0]
    while len(sh) < 3:
        sh.append(0.0)
    m_shear[1, 0] = float(sh[0])  # xy
    m_shear[2, 0] = float(sh[1])  # xz
    m_shear[2, 1] = float(sh[2])  # yz

    rx, ry, rz = float(rotate[0]), float(rotate[1]), float(rotate[2])
    m_rot = _get_rotation_from_euler(rx, ry, rz, rot_order)

    tx, ty, tz = float(translate[0]), float(translate[1]), float(translate[2])
    m_trans = Gf.Matrix4d().SetTranslate(Gf.Vec3d(tx, ty, tz))

    xo = xform_order.strip()
    if xo == "Scale Trans Rot":
        local_xform = m_scale * m_shear * m_trans * m_rot
    elif xo == "Rot Scale Trans":
        local_xform = m_rot * m_scale * m_shear * m_trans
    elif xo == "Rot Trans Scale":
        local_xform = m_rot * m_trans * m_scale * m_shear
    elif xo == "Trans Scale Rot":
        local_xform = m_trans * m_scale * m_shear * m_rot
    elif xo == "Trans Rot Scale":
        local_xform = m_trans * m_rot * m_scale * m_shear
    else:  # default "Scale Rot Trans"
        local_xform = m_scale * m_shear * m_rot * m_trans

    prx, pry, prz = float(pivot_rotate[0]), float(pivot_rotate[1]), float(pivot_rotate[2])
    m_pr = _get_rotation_from_euler(prx, pry, prz, rot_order)
    m_pr_inv = m_pr.GetInverse()

    ptx, pty, ptz = float(pivot_translate[0]), float(pivot_translate[1]), float(pivot_translate[2])
    m_pt = Gf.Matrix4d().SetTranslate(Gf.Vec3d(ptx, pty, ptz))
    m_pt_inv = Gf.Matrix4d().SetTranslate(Gf.Vec3d(-ptx, -pty, -ptz))

    return m_pt_inv * m_pr_inv * local_xform * m_pr * m_pt
