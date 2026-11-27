import numpy as np
import pytest

from svipipe import projection, synthetic

PANO = synthetic.coded_panorama(1024, 512)


def centre_direction(view):
    h, w = view.shape[:2]
    theta, phi = synthetic.decode_direction(view[h // 2 - 1:h // 2 + 1, w // 2 - 1:w // 2 + 1])
    # average angles on the circle for theta
    t = np.degrees(np.arctan2(np.sin(np.radians(theta)).mean(), np.cos(np.radians(theta)).mean()))
    return t, phi.mean()


def wrap(d):
    return (d + 180) % 360 - 180


@pytest.mark.parametrize("yaw", [0, 45, 90, 180, 270, 315])
@pytest.mark.parametrize("pitch", [0, 10, -10])
def test_view_centre_points_at_yaw_and_pitch(yaw, pitch):
    view = projection.render_view(PANO, yaw, 90, 256, 128, pitch, interpolation="nearest")
    theta, phi = centre_direction(view)
    assert abs(wrap(theta - yaw)) < 1.5
    assert phi == pytest.approx(pitch, abs=1.0)


def test_horizontal_field_of_view():
    view = projection.render_view(PANO, 0, 90, 256, 128, 0, interpolation="nearest")
    theta, _ = synthetic.decode_direction(view)
    assert theta[64, 0] == pytest.approx(-45, abs=1.5)
    assert theta[64, -1] == pytest.approx(45, abs=1.5)


def test_seam_is_continuous():
    # yaw 180 is centred on the panorama's left/right edge
    view = projection.render_view(PANO, 180, 90, 256, 128, 0, interpolation="nearest")
    theta, _ = synthetic.decode_direction(view)
    rel = wrap(theta[64] - 180)          # should run smoothly from -45 to +45
    assert rel.min() > -47 and rel.max() < 47
    assert np.all(np.diff(rel) > -2)     # no jump back at the seam


def test_shift_yaw_matches_direct_render():
    mx, my = projection.view_maps(1024, 512, 128, 64, 90, 0)
    a = projection.render(PANO, projection.shift_yaw(mx, 1024, 90), my, "nearest")
    b = projection.render_view(PANO, 90, 90, 128, 64, 0, interpolation="nearest")
    assert np.array_equal(a, b)
