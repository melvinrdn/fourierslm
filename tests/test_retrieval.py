import numpy as np
import pytest

from fourierslm import focus_grid, intensity, propagate, retrieval, slm_field, slm_grid

LAM, F, W, N = 1030e-9, 0.5, 2e-3, 128
X, Y = slm_grid(size=10 * W, n=N)
x, _ = focus_grid(X, Y, LAM, F, pad=1)
DX = x[1] - x[0]
XX, YY = np.meshgrid(x, x)
BEAM = intensity.gaussian(X, Y, W)
SPOTS = sum(np.exp(-((XX - s * 10 * DX) ** 2 + YY**2) / (2 * (3 * DX) ** 2)) for s in (-1, 1))


def made_by(phase):
    return propagate.focus(slm_field(BEAM, phase), X, Y, x, x, LAM, F)


@pytest.mark.parametrize("method", ["gs", "weighted", "mraf"])
def test_design_makes_the_target_through_focus(method):
    r = retrieval.design(BEAM, SPOTS, X, Y, x, x, LAM, F, method=method, signal=SPOTS > 0.01, max_iter=100)
    assert np.allclose(r.field, made_by(r.phase), rtol=0, atol=1e-9 * np.abs(r.field).max())
    assert r.cost_history[-1] < 0.1 * r.cost_history[0]
    assert np.corrcoef(np.abs(r.field).ravel() ** 2, SPOTS.ravel())[0, 1] > 0.98


def test_complex_design_makes_a_vortex():
    r2 = np.hypot(XX, YY) / (6 * DX)
    target = (XX + 1j * YY) / (6 * DX) * np.exp(-(r2**2) / 2)
    signal = np.abs(target) > 0.05 * np.abs(target).max()
    r = retrieval.design(BEAM, target, X, Y, x, x, LAM, F, method="complex", signal=signal, max_iter=100)
    assert retrieval.complex_fidelity(made_by(r.phase), target, signal) > 0.98


def test_design_runs_in_single_precision():
    r = retrieval.design(BEAM.astype(np.float32), SPOTS.astype(np.float32), X, Y, x, x, LAM, F, max_iter=5)
    assert r.field.dtype == np.complex64


def test_design_refuses_a_missing_signal_and_unknown_method():
    with pytest.raises(ValueError, match="signal"):
        retrieval.design(BEAM, SPOTS, X, Y, x, x, LAM, F, method="mraf")
    with pytest.raises(ValueError, match="method"):
        retrieval.design(BEAM, SPOTS, X, Y, x, x, LAM, F, method="fienup")


@pytest.fixture(scope="module")
def planes():
    """A beam with a phase aberration through five planes by free propagation, and its images."""
    n, pitch = 96, 5e-6
    u = (np.arange(n) - n // 2) * pitch
    UU, VV = np.meshgrid(u, u)
    E = np.exp(-(UU**2 + VV**2) / (40e-6) ** 2) * np.exp(
        2j * (np.sin(UU / 30e-6 + 1) * np.cos(VV / 40e-6) + UU * VV / (50e-6) ** 2)
    )
    z = np.linspace(-4e-3, 4e-3, 5)
    fields = propagate.free(E, pitch, LAM, z)
    return fields, np.abs(fields) ** 2, z, pitch


def test_stack_retrieves_the_fields_of_a_simulated_stack(planes):
    fields, images, z, pitch = planes
    r = retrieval.stack(images, z, pitch, LAM, max_iter=300)
    assert r.fields.shape == fields.shape and r.cost_history.shape[0] == len(z)
    assert r.corr.min() > 0.999
    assert all(retrieval.complex_fidelity(a, b) > 0.99 for a, b in zip(r.fields, fields, strict=True))


def test_stack_runs_in_single_precision_on_integer_images(planes):
    _, images, z, pitch = planes
    r = retrieval.stack(np.round(1e3 * images / images.max()).astype(np.uint16), z, pitch, LAM, max_iter=20)
    assert r.fields.dtype == np.complex64


def test_stack_refuses_images_that_do_not_match_z(planes):
    _, images, z, pitch = planes
    with pytest.raises(ValueError, match="match z"):
        retrieval.stack(images, z[:-1], pitch, LAM)
