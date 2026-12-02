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
    r = retrieval.design(BEAM, SPOTS, X, Y, x, x, LAM, F, method=method, region=SPOTS > 0.01, max_iter=100)
    assert np.allclose(r.field, made_by(r.phase), rtol=0, atol=1e-9 * np.abs(r.field).max())
    assert r.cost_history.shape == (r.iterations,) and r.cost_history[-1] < 0.1 * r.cost_history[0]
    assert np.corrcoef(np.abs(r.field).ravel() ** 2, SPOTS.ravel())[0, 1] > 0.98


def test_complex_design_makes_a_vortex():
    r2 = np.hypot(XX, YY) / (6 * DX)
    target = (XX + 1j * YY) / (6 * DX) * np.exp(-(r2**2) / 2)
    region = np.abs(target) > 0.05 * np.abs(target).max()
    r = retrieval.design(BEAM, target, X, Y, x, x, LAM, F, method="complex", region=region, max_iter=100)
    assert retrieval.complex_fidelity(made_by(r.phase), target, region) > 0.98


def test_design_on_a_rectangular_slm_and_its_focus_grid():
    """A panel of 96 × 64 pixels on the whole focal plane, by FFT, where an iteration is exact."""
    Xr, Yr = slm_grid(n=(96, 64), pitch=8e-6)
    u, v = focus_grid(Xr, Yr, LAM, 0.05, pad=1)
    beam = intensity.gaussian(Xr, Yr, 0.1e-3)
    uu, vv = np.meshgrid(u, v)
    du = u[1] - u[0]
    target = sum(np.exp(-((uu - s * 10 * du) ** 2 + vv**2) / (2 * (3 * du) ** 2)) for s in (-1, 1))
    r = retrieval.design(beam, target, Xr, Yr, u, v, LAM, 0.05, method="weighted", max_iter=100)
    assert r.phase.shape == (64, 96) and r.field.shape == (96, 96)
    assert np.corrcoef(np.abs(r.field).ravel() ** 2, target.ravel())[0, 1] > 0.95


def test_design_on_a_rectangular_slm_and_a_fine_window():
    """Two spots 0.6 mm apart, sampled every 25 µm, from a panel of 128 × 96 pixels, through the matrix FT."""
    Xr, Yr = slm_grid(n=(128, 96), pitch=8e-6)
    beam = intensity.gaussian(Xr, Yr, 0.15e-3)  # focus radius 0.11 mm
    u = np.arange(-32, 33) * 25e-6
    uu, vv = np.meshgrid(u, u)
    target = sum(np.exp(-((uu - s) ** 2 + vv**2) / (2 * (80e-6) ** 2)) for s in (-0.3e-3, 0.3e-3))
    r = retrieval.design(beam, target, Xr, Yr, u, u, LAM, 0.05, method="weighted", max_iter=100)
    made = propagate.focus(slm_field(beam, r.phase), Xr, Yr, u, u, LAM, 0.05)
    assert r.phase.shape == (96, 128) and np.allclose(r.field, made, rtol=0, atol=1e-9 * np.abs(made).max())
    assert np.corrcoef(np.abs(r.field).ravel() ** 2, target.ravel())[0, 1] > 0.95


def test_design_runs_in_single_precision():
    r = retrieval.design(BEAM.astype(np.float32), SPOTS.astype(np.float32), X, Y, x, x, LAM, F, max_iter=5)
    assert r.field.dtype == np.complex64


def test_design_refuses_a_missing_region_and_unknown_method():
    with pytest.raises(ValueError, match="region"):
        retrieval.design(BEAM, SPOTS, X, Y, x, x, LAM, F, method="mraf")
    with pytest.raises(ValueError, match="method"):
        retrieval.design(BEAM, SPOTS, X, Y, x, x, LAM, F, method="fienup")


def test_complex_fidelity():
    a = SPOTS * np.exp(1j * XX / DX)
    assert np.isclose(retrieval.complex_fidelity(3j * a, a), 1)
    assert retrieval.complex_fidelity(np.conj(a), a) < 0.5  # the same intensity with another phase
    assert np.isclose(retrieval.complex_fidelity(a * (XX > 0), a, region=XX > 0), 1)
    assert retrieval.complex_fidelity(0 * a, a) == 0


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
    r = retrieval.stack(images, pitch, LAM, z, max_iter=300)
    assert r.fields.shape == fields.shape and r.cost_history.shape[0] == len(z)
    assert r.corr.min() > 0.999
    assert all(retrieval.complex_fidelity(a, b) > 0.99 for a, b in zip(r.fields, fields, strict=True))


def test_stack_runs_in_single_precision_on_integer_images(planes):
    _, images, z, pitch = planes
    r = retrieval.stack(np.round(1e3 * images / images.max()).astype(np.uint16), pitch, LAM, z, max_iter=20)
    assert r.fields.dtype == np.complex64


def test_stack_refuses_images_that_do_not_match_z(planes):
    _, images, z, pitch = planes
    with pytest.raises(ValueError, match="match z"):
        retrieval.stack(images, pitch, LAM, z[:-1])
