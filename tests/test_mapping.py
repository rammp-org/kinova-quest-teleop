import numpy as np
from scipy.spatial.transform import Rotation

from kinova_teleop.mapping import ClutchedDeltaMapper, MappingConfig
from kinova_teleop.transforms import make_pose, angle_between

EE_REF_POS = np.array([0.45, 0.0, 0.35])
EE_REF_ROT = Rotation.from_quat([0, 1, 0, 0])  # tool down


def ctrl(pos, rot=None):
    return make_pose(pos, rot if rot is not None else Rotation.identity())


def engage(mapper, ctrl_pos, ctrl_rot=None):
    """Rising-edge engage at a controller pose; returns the first result."""
    return mapper.update(ctrl(ctrl_pos, ctrl_rot), True, EE_REF_POS, EE_REF_ROT)


def test_holds_ee_before_engage():
    m = ClutchedDeltaMapper()
    r = m.update(ctrl([0, 0, 0]), False, EE_REF_POS, EE_REF_ROT)
    assert not r.engaged
    assert np.allclose(r.pos, EE_REF_POS)


def test_first_engage_output_is_ee_reference():
    m = ClutchedDeltaMapper()
    r = engage(m, [0, 0, 0])
    assert r.engaged
    assert np.allclose(r.pos, EE_REF_POS)
    assert angle_between(r.rot, EE_REF_ROT) < 1e-9


def test_translation_maps_to_ee_translation():
    m = ClutchedDeltaMapper(MappingConfig(trans_smooth=1.0, rot_smooth=1.0))
    engage(m, [0.0, 0.0, 0.0])
    # Move controller +0.10 m in x over small (<jump_tol) steps.
    r = None
    for x in np.linspace(0.02, 0.10, 5):
        r = m.update(ctrl([x, 0, 0]), True, EE_REF_POS, EE_REF_ROT)
    assert np.allclose(r.pos, EE_REF_POS + [0.10, 0, 0], atol=1e-6)


def test_rotation_does_not_move_position_decoupled():
    m = ClutchedDeltaMapper(MappingConfig(trans_smooth=1.0, rot_smooth=1.0))
    engage(m, [0, 0, 0])
    # Rotate controller in place; position must stay at the EE reference.
    r = None
    for deg in np.linspace(5, 25, 5):
        rot = Rotation.from_euler("z", deg, degrees=True)
        r = m.update(ctrl([0, 0, 0], rot), True, EE_REF_POS, EE_REF_ROT)
    assert np.allclose(r.pos, EE_REF_POS, atol=1e-9)


def test_R_align_rotates_translation_axis():
    # R_align maps controller +x onto base +y.
    cfg = MappingConfig(trans_smooth=1.0,
                        R_align=Rotation.from_euler("z", 90, degrees=True))
    m = ClutchedDeltaMapper(cfg)
    engage(m, [0, 0, 0])
    r = None
    for x in np.linspace(0.02, 0.10, 5):
        r = m.update(ctrl([x, 0, 0]), True, EE_REF_POS, EE_REF_ROT)
    assert np.allclose(r.pos, EE_REF_POS + [0, 0.10, 0], atol=1e-6)


def test_jump_is_rejected():
    m = ClutchedDeltaMapper(MappingConfig(trans_smooth=1.0))
    engage(m, [0, 0, 0])
    m.update(ctrl([0.02, 0, 0]), True, EE_REF_POS, EE_REF_ROT)
    before = m._cmd_pos.copy()
    # A 0.5 m teleport in one tick exceeds jump_pos_tol (0.05).
    r = m.update(ctrl([0.52, 0, 0]), True, EE_REF_POS, EE_REF_ROT)
    assert r.rejected
    assert np.allclose(r.pos, before)


def test_disengage_freezes_pose():
    m = ClutchedDeltaMapper(MappingConfig(trans_smooth=1.0))
    engage(m, [0, 0, 0])
    for x in np.linspace(0.02, 0.06, 3):
        m.update(ctrl([x, 0, 0]), True, EE_REF_POS, EE_REF_ROT)
    frozen = m._cmd_pos.copy()
    # Release grip and keep moving the controller: output must not change.
    r = m.update(ctrl([0.5, 0, 0]), False, EE_REF_POS, EE_REF_ROT)
    assert not r.engaged
    assert np.allclose(r.pos, frozen)
    r2 = m.update(ctrl([0.9, 0.3, 0.2]), False, EE_REF_POS, EE_REF_ROT)
    assert np.allclose(r2.pos, frozen)


def test_reengage_recaptures_reference():
    m = ClutchedDeltaMapper(MappingConfig(trans_smooth=1.0))
    engage(m, [0, 0, 0])
    for x in np.linspace(0.02, 0.06, 3):
        m.update(ctrl([x, 0, 0]), True, EE_REF_POS, EE_REF_ROT)
    moved = m._cmd_pos.copy()
    m.update(ctrl([0.06, 0, 0]), False, EE_REF_POS, EE_REF_ROT)  # disengage
    # Re-engage at a new controller location with the EE now at `moved`.
    r = m.update(ctrl([1.0, 1.0, 1.0]), True, moved, EE_REF_ROT)
    assert np.allclose(r.pos, moved)  # no jump on re-engage
