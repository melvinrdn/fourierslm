import numpy as np

from fourierslm import analysis, phase

u = (np.arange(201) - 100) * 1e-6
U, V = np.meshgrid(u, u)
R, PSI = np.hypot(U, V), np.arctan2(V, U)
RING = np.exp(-(((R - 30e-6) / 10e-6) ** 2))


def test_sample_on_circle():
    azimuth, v = analysis.sample_on_circle(RING * np.exp(2j * PSI), u, u, 30e-6, n=8, start=np.pi / 4)
    assert np.allclose(azimuth, np.pi / 4 * np.arange(1, 9))
    assert np.allclose(v, np.exp(2j * azimuth), atol=1e-3)


def test_phase_winding_counts_the_charge():
    for charge in (-2, 1, 3):
        assert analysis.phase_winding(RING * np.exp(1j * charge * PSI), u, u, 30e-6) == charge
    assert analysis.phase_winding(RING * np.exp(0.4j * PSI), u, u, 30e-6) == 0  # steps back at its cut


def test_azimuthal_phase_slope_measures_a_fractional_charge():
    field = RING * np.exp(1j * phase.vortex(u, u, 0.3, rotation=0.5))
    slope, rms = analysis.azimuthal_phase_slope(field, u, u, 30e-6, rotation=0.5)
    assert np.isclose(slope, 0.3, atol=1e-3) and rms < 1e-2


def test_oam_spectrum_of_a_fractional_vortex():
    ell, power = analysis.oam_spectrum(RING * np.exp(0.3j * PSI), u, u, [25e-6, 30e-6, 35e-6], l_max=3)
    sinc2 = np.sinc(0.3 - ell) ** 2
    assert np.array_equal(ell, np.arange(-3, 4)) and np.isclose(power.sum(), 1)
    assert np.allclose(power, sinc2 / sinc2.sum(), atol=0.01)


def test_centroid():
    spot = np.exp(-((U - 12e-6) ** 2 + (V + 7e-6) ** 2) / 15e-6**2)
    assert np.allclose(analysis.centroid(spot, u, u), (12e-6, -7e-6), atol=1e-9)


def test_ring_radius_and_support_diameter():
    assert abs(analysis.ring_radius(RING, u, u) - 30e-6) < 0.3e-6
    assert abs(analysis.ring_radius(RING, u, u, bins=100, r_max=50e-6) - 30e-6) < 0.6e-6
    disk = (np.hypot(U - 10e-6, V) <= 40e-6).astype(float)
    assert abs(analysis.support_diameter(disk, u, u, level=0.5) - 100e-6) < 2e-6  # about the axis
    center = analysis.centroid(disk, u, u)
    assert abs(analysis.support_diameter(disk, u, u, level=0.5, center=center) - 80e-6) < 2e-6


def test_ring_radius_about_a_center():
    ring = np.exp(-(((np.hypot(U - 20e-6, V + 10e-6) - 30e-6) / 10e-6) ** 2))
    assert abs(analysis.ring_radius(ring, u, u, center=(20e-6, -10e-6)) - 30e-6) < 0.3e-6
