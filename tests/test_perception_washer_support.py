from types import SimpleNamespace

import numpy as np
import pytest

from rc.oracle import fastener_state as fs
from rc.oracle.fastener_teacher import Teacher
from rc.perception import fastener_source as source


class Wrist:
    width, height, focal = 640, 360, 200.0
    position = np.array([0.0, 0.0, 0.23])
    mat = np.eye(3)

    def unproject_ray(self, u, v):
        return self.position, np.array([(u - self.width / 2) / self.focal,
                                        (v - self.height / 2) / self.focal, -1.0])

    def project(self, points):
        x, y, z = (points - self.position).T
        return self.width / 2 - self.focal * x / z, self.height / 2 - self.focal * y / z, -z


def scene(center=(0.06, 0.025), seen_z=0.0015):
    camera = Wrist()
    part = fs.PartState('p0', 'washer_m16', np.array([*center, 0.036]), np.eye(3))
    fixture = fs.FixtureState(0.60, 0.55, np.pi / 3, 0.115, (-0.026, 0.125), (0.125, 0.115))
    state = fs.FastenerState(0, 'test', {part.name: part}, {}, fixture, [])
    u, v, _ = camera.project(np.array([*center, seen_z]))
    half_width = camera.focal * part.kit.outer_diameter / (2 * (camera.position[2] - seen_z - 0.0015))
    det = SimpleNamespace(kind='washer', class_name=part.kit_id, conf=0.96,
                          kpts_xy=np.array([[u, v], [u, v], [u, v]]),
                          xyxy=(u - half_width, v - half_width, u + half_width, v + half_width),
                          usable_kpt=lambda k, *_: k == 0)
    return state, part, camera, det


def test_geometry_selects_table_for_a_supported_box():
    state, part, camera, det = scene()
    np.testing.assert_allclose(source._washer_table_center(part, det, camera, state), [0.06, 0.025, 0.0015])


@pytest.mark.parametrize('case', ['elevated', 'low_confidence', 'wrong_kit', 'clipped', 'neighbor', 'block_ray'])
def test_geometry_rejects_conflicting_evidence(case):
    state, part, camera, det = scene(seen_z=0.036) if case == 'elevated' else scene()
    if case == 'low_confidence':
        det.conf = 0.79
    elif case == 'wrong_kit':
        det.class_name = 'washer_m20'
    elif case == 'clipped':
        det.xyxy = (1, *det.xyxy[1:])
    elif case == 'neighbor':
        state.parts['p1'] = fs.PartState('p1', 'bolt_m16x50', np.array([0.08, 0.025, 0.08]), np.eye(3))
    elif case == 'block_ray':
        state, part, camera, det = scene(center=(0.23, 0.0))
        # The two hypothesis centers are outside the expanded footprint. The ray at block height is inside it.
        state.fixture = fs.FixtureState(0.0, 0.0, np.pi / 7, 0.115, (-0.026, 0.125), (0.125, 0.115))
    assert source._washer_table_center(part, det, camera, state) is None


@pytest.mark.parametrize(('flag', 'name', 'miss_step', 'invalidate', 'corrected'), [
    (None, 'p0', 50, None, False),
    ('0', 'p0', 50, None, False),
    ('1', 'p1', 50, None, False),
    ('1', 'p0', 2, None, False),
    ('1', 'p0', 63, None, False),
    ('1', 'p0', 50, 'held', False),
    ('1', 'p0', 50, 'grasped', False),
    ('1', 'p0', 50, 'released', False),
    ('1', 'p0', 50, 'reset', False),
    ('1', 'p0', 50, 'invalid_center', False),
    ('1', 'p0', 3, None, True),
    ('1', 'p0', 62, None, True),
])
def test_relook_requires_enabled_recent_unheld_miss(monkeypatch, flag, name, miss_step, invalidate, corrected):
    state, part, camera, det = scene()
    if flag is None:
        monkeypatch.setenv('RC_WASHER_SUPPORT_PLANE', '0')   # default is on in the lean build: None = explicit off
    else:
        monkeypatch.setenv('RC_WASHER_SUPPORT_PLANE', flag)
    monkeypatch.setenv('RC_WRIST_BIAS', 'legacy')
    monkeypatch.setattr(source, 'RELOOK_MOVE_GATE_M', 0.0)
    monkeypatch.setattr(source, '_decode', lambda _: np.zeros((360, 640, 3), dtype=np.uint8))
    detector = SimpleNamespace(predict_views=lambda _: {'wrist': [det]})
    api = SimpleNamespace(get_detector=lambda: detector, make_wrist_camera=lambda **_: camera)
    monkeypatch.setattr(source, '_imports', lambda: (fs, None, None, api))
    estimator = source.Estimator()
    estimator.state = state
    estimator.hint('empty_washer_close', name, miss_step)
    if invalidate == 'held':
        estimator.held = 'p1'
    elif invalidate in ('grasped', 'released'):
        estimator.hint(invalidate, 'p1', miss_step + 1)
    elif invalidate == 'reset':
        monkeypatch.setattr(estimator, '_full', lambda *_args, **_kwargs: None)
        estimator.update({}, 0)
    elif invalidate == 'invalid_center':
        det.usable_kpt = lambda key, *_: key == 1
    step = 63

    geometry = source._washer_table_center
    calls = []

    def record(*args):
        calls.append(True)
        return geometry(*args)

    monkeypatch.setattr(source, '_washer_table_center', record)
    assert estimator._wrist_relook({}, step, part.name)
    assert len(calls) == int(corrected)
    position = estimator.state.parts[part.name].pos
    if corrected:
        np.testing.assert_allclose(position, [0.06 - 0.0009, 0.025 - 0.0042, 0.0015])
        assert estimator.log[-2] == {'step': step, 'kind': 'washer_support_plane', 'part': 'p0',
                                     'miss_step': miss_step, 'old_z': 0.036, 'table_z': pytest.approx(0.0015)}
    else:
        assert position[2] == 0.036
        assert not any(event['kind'] == 'washer_support_plane' for event in estimator.log)


@pytest.mark.parametrize(('platform', 'soft', 'reading', 'sent'), [
    ('sim', True, 0.40, True), ('sim', False, 0.09, True), ('sim', False, 0.10, False),
    ('real', False, 0.029, True), ('real', True, 0.04, False),
])
def test_teacher_reports_empty_soft_or_full_close(platform, soft, reading, sent):
    hints = []
    teacher = SimpleNamespace(platform=platform, cfg=SimpleNamespace(soft_hold_check=True),
                              _soft_gap=0.020 if soft else None, _soft_close=0.24 if soft else None,
                              empty_reading=0.01, _reading=lambda: reading, step=17,
                              src=SimpleNamespace(hint=lambda *args: hints.append(args)))
    Teacher._report_empty_washer_close(teacher, 'p0')
    assert hints == ([('empty_washer_close', 'p0', 17)] if sent else [])
