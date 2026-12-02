"""Benchmark fourierslm against the analytic Gaussian beam, and time the FFT, the matrix FT and a phase design.

A Gaussian beam of radius w with a flat wavefront on the SLM gives in the back focal plane, by the FT formula with the
curvature of Goodman (5-19), a Gaussian of radius w₀ = λf/(πw) with the curvature (1 − L/f)/f. Free space adds z to
its complex radius 1/q₀ = (1 − L/f)/f + 2i/(kw₀²), so that

    E(r, z) = E_f · q₀/(q₀ + z) · exp[ikr²/(2(q₀ + z))],    E_f = −i·√I₀,

with E_f the on-axis field in the back focal plane and I₀ = 2P/(πw₀²).

The speed table times `focus` by FFT and by the matrix FT on the same grids, which gives the constant of the rule
that chooses between them, `propagate._FFT_COST`. The design table times `retrieval.design` on a 1920 × 1200 panel.

Figures go to docs/_static/benchmark, tables to docs/benchmark_results.md. Run from the root of fourierslm:
    uv run --with matplotlib python benchmarks/analytic/run.py
"""

import time
from pathlib import Path

import matplotlib
import numpy as np

from fourierslm import focus_grid, intensity, propagate, retrieval, slm_field, slm_grid

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DOCS = HERE.parents[1] / "docs"
FIGS = DOCS / "_static" / "benchmark"
LAM, F, PITCH, W, P = 1030e-9, 0.5, 8e-6, 1.2e-3, 1.0  # 1/e² radius W on the SLM, power P
X, Y = slm_grid(n=1200, pitch=PITCH)  # the short side of a 1920 × 1200 SLM
XP, YP = slm_grid(n=(1920, 1200), pitch=PITCH)  # the whole panel
W0 = LAM * F / (np.pi * W)
ZR = np.pi * W0**2 / LAM
Z = np.linspace(-4, 4, 81) * ZR
SCAN = "z from −4 z_R to 4 z_R"
L_SLM = (F, 0.3)  # SLM in the front focal plane, and 20 cm closer to the lens
CROP = 2.5e-3  # half width of the focal plane kept for free, 4 radii at 4 z_R


def analytic(x, y, z, L):
    """Gaussian beam through the setup, on the window (x, y), shape (len(z), len(y), len(x))."""
    k, z = 2 * np.pi / LAM, np.atleast_1d(z)[:, None, None]
    q0 = 1 / ((1 - L / F) / F + 2j / (k * W0**2))
    E_f = np.sqrt(2 * P / (np.pi * W0**2)) / 1j
    return E_f * q0 / (q0 + z) * np.exp(1j * k * (x[None, None, :] ** 2 + y[None, :, None] ** 2) / (2 * (q0 + z)))


def err(a, b):
    """Largest difference relative to the largest value of b."""
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def best(run, repeats=3):
    """Shortest time of a few runs [s]."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    """Accuracy, speed and design tables, and figure."""
    E = slm_field(intensity.gaussian(X, Y, W, P), 0)
    FIGS.mkdir(parents=True, exist_ok=True)
    lines = accuracy(E) + speed() + design()
    (DOCS / "benchmark_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    figure(E)


def scan(E, L):
    """Back focal plane by focus on ±CROP, then free to the planes Z, with its coordinates."""
    u, _ = focus_grid(X, Y, LAM, F, window=2 * CROP)
    return propagate.free(propagate.focus(E, X, Y, u, u, LAM, F, slm_distance=L), u[1] - u[0], LAM, Z), u


def accuracy(E):
    """Field against the analytic beam on ±3w₀, relative to its peak, in the focal plane and over the scan."""
    lines = ["| SLM | SLM–lens distance | method | precision | planes | error |", "|---|---|---|---|---|---|"]
    u, _ = focus_grid(X, Y, LAM, F)
    s = np.abs(u) <= 3 * W0
    fine = np.arange(-3 * W0, 3 * W0, 2e-6)  # samples of 2 µm, 13 times finer than the focal grid
    E_panel = slm_field(intensity.gaussian(XP, YP, W, P), 0)
    for L in L_SLM:
        row = f"| 1200 × 1200 | {L * 100:.0f} cm |"
        for dtype, name in ((complex, "complex128"), (np.complex64, "complex64")):
            fft = propagate.focus(E.astype(dtype), X, Y, u, u, LAM, F, slm_distance=L)[np.ix_(s, s)]
            lines.append(
                f"{row} `focus`, FFT | {name} | back focal plane | {err(fft, analytic(u[s], u[s], 0, L)[0]):.1e} |"
            )
            mft = propagate.MatrixFourierTransform(X, Y, fine, fine, LAM, F, L).focus(E.astype(dtype))
            e = err(mft, analytic(fine, fine, 0.0, L)[0])
            lines.append(f"{row} `MatrixFourierTransform`, samples of 2 µm | {name} | back focal plane | {e:.1e} |")
        fft = propagate.focus(E, X, Y, u, u, LAM, F, slm_distance=L)[np.ix_(s, s)]
        mft = propagate.MatrixFourierTransform(X, Y, u[s], u[s], LAM, F, L).focus(E)
        lines.append(
            f"{row} `MatrixFourierTransform` against the FFT | complex128 | back focal plane | {err(mft, fft):.1e} |"
        )
        num, v = scan(E, L)
        c = np.abs(v) <= 3 * W0
        e = err(num[:, c][:, :, c], analytic(v[c], v[c], Z, L))
        lines.append(f"{row} `focus`, then `free` on ±{CROP * 1e3:.1f} mm | complex128 | {SCAN} | {e:.1e} |")
        up, _ = focus_grid(XP, YP, LAM, F)
        sp = np.abs(up) <= 3 * W0
        e = err(propagate.focus(E_panel, XP, YP, up, up, LAM, F, L)[np.ix_(sp, sp)], analytic(up[sp], up[sp], 0, L)[0])
        lines.append(f"| 1920 × 1200 | {L * 100:.0f} cm | `focus`, FFT | complex128 | back focal plane | {e:.1e} |")
        e = err(propagate.focus(E_panel, XP, YP, fine, fine, LAM, F, L), analytic(fine, fine, 0.0, L)[0])
        lines.append(
            f"| 1920 × 1200 | {L * 100:.0f} cm | `focus`, matrix FT, samples of 2 µm | complex128 | back focal plane "
            f"| {e:.1e} |"
        )
    caption = (
        f"Gaussian beam of radius {W * 1e3:.1f} mm on {PITCH * 1e6:.0f} µm pixels, {LAM * 1e9:.0f} nm, "
        f"f = {F * 100:.0f} cm, so w₀ = {W0 * 1e6:.0f} µm and z_R = {ZR * 100:.1f} cm. Largest difference with the "
        "analytic beam over a window of ±3w₀, relative to the peak. The row against the FFT is the difference between "
        "the two methods on the same samples.\n"
    )
    return ["### Accuracy\n", caption, *lines, ""]


def speed():
    """Time of `focus` by FFT and by the matrix FT on the same grids, and the constant of the rule between them."""
    lines = [
        "| SLM | side N of the FFT | focal samples | FFT [ms] | matrix FT [ms] | `focus` takes |",
        "|---|---|---|---|---|---|",
    ]
    rule = propagate._FFT_COST
    rng = np.random.default_rng(0)
    constants, right, loss = [], 0, 1.0
    for n in (1024, (1920, 1200), 2048):
        Xs, Ys = slm_grid(n=n, pitch=PITCH)
        E = rng.standard_normal((len(Ys), len(Xs))) + 0j
        for pad in (1, 2, 4):
            u, _ = focus_grid(Xs, Ys, LAM, F, pad)
            for part in (1, 4, 16):  # the whole grid, then windows of a quarter and a sixteenth of its side
                h = len(u) // (2 * part)
                x = u if part == 1 else u[len(u) // 2 - h : len(u) // 2 + h + 1]
                takes_fft = propagate._fft_size_of(Xs, Ys, x, x, LAM, F) is not None
                propagate._FFT_COST = 0.0  # the FFT whatever its cost
                N = propagate._fft_size_of(Xs, Ys, x, x, LAM, F)
                t_fft = best(lambda Xs=Xs, Ys=Ys, x=x, E=E: propagate.focus(E, Xs, Ys, x, x, LAM, F))
                propagate._FFT_COST = rule
                t_mft = best(
                    lambda Xs=Xs, Ys=Ys, x=x, E=E: propagate.MatrixFourierTransform(Xs, Ys, x, x, LAM, F).focus(E)
                )
                constants.append(t_fft / (N**2 * np.log2(N)) / (t_mft / propagate._mft_cost(Xs, Ys, x, x)))
                right += takes_fft == (t_fft < t_mft)
                loss = max(loss, (t_fft if takes_fft else t_mft) / min(t_fft, t_mft))
                slm = f"{len(Xs)} × {len(Ys)}"
                lines.append(
                    f"| {slm} | {N} | {len(x)} × {len(x)} | {t_fft * 1e3:.1f} | {t_mft * 1e3:.1f} "
                    f"| {'FFT' if takes_fft else 'matrix FT'} |"
                )
    low, mid, high = np.percentile(constants, [25, 50, 75])
    caption = (
        "Time of one call of `focus` in complex128, the shortest of three, by one FFT of N × N and by the matrix FT "
        "with its kernels built in the call. The focal samples are the grid of `focus_grid` for pads of 1, 2 and 4, "
        "and windows of a quarter and a sixteenth of its side. An FFT takes a time proportional to N²·log₂N and the "
        "matrix FT to its number of operations, len(y)·len(X)·(len(Y) + len(x)) in the cheaper order. The ratio of "
        f"the two constants is {mid:.0f} here, from {low:.0f} to {high:.0f} for half of the cases. `focus` takes the "
        f"FFT when {rule:.0f}·N²·log₂N is below the operations of the matrix FT, the low side of that range. That "
        f"choice is the faster one in {right} of the {len(constants)} cases, and takes at most "
        f"{(loss - 1) * 100:.0f} % longer than the other.\n"
    )
    return ["### Speed\n", caption, *lines, ""]


def design():
    """`retrieval.design` of a 5 × 5 array of spots from the 1920 × 1200 panel, by FFT and by the matrix FT."""
    lines = [
        "| focal grid | method | time per iteration [ms] | power in the spots | spread of their powers |",
        "|---|---|---|---|---|",
    ]
    beam = intensity.gaussian(XP, YP, W, P)
    spots = [(i * 1e-3, j * 1e-3) for i in range(-2, 3) for j in range(-2, 3)]  # 1 mm apart
    whole, _ = focus_grid(XP, YP, LAM, F, pad=1)
    fine = np.arange(-300, 301) * 10e-6
    iterations = 30
    for u, grid in ((whole, "`focus_grid`, pad 1, 1920 × 1920"), (fine, "±3 mm in samples of 10 µm, 601 × 601")):
        uu, vv = np.meshgrid(u, u)
        target = sum(np.exp(-2 * ((uu - a) ** 2 + (vv - b) ** 2) / W0**2) for a, b in spots)
        start = time.perf_counter()
        r = retrieval.design(beam, target, XP, YP, u, u, LAM, F, method="weighted", max_iter=iterations, tol=0)
        t = (time.perf_counter() - start) / iterations
        E = slm_field(beam, r.phase)
        powers = []
        for a, b in spots:  # the field of the phase on ±2w₀ around each spot, in samples of 10 µm
            v = np.arange(-2 * W0, 2 * W0, 10e-6)
            powers.append(np.sum(np.abs(propagate.focus(E, XP, YP, a + v, b + v, LAM, F)) ** 2) * 10e-6**2)
        method = "FFT" if propagate._fft_size_of(XP, YP, u, u, LAM, F) else "matrix FT"
        lines.append(
            f"| {grid} | {method} | {t * 1e3:.0f} | {np.sum(powers) / P * 100:.0f} % "
            f"| {np.std(powers) / np.mean(powers) * 100:.1f} % |"
        )
    caption = (
        f'`design` with `method="weighted"` and {iterations} iterations, for a 5 × 5 array of Gaussian spots of '
        f"radius w₀, 1 mm apart, from the beam of the accuracy table on the 1920 × 1200 panel. The powers are those "
        "of the field that `focus` gives for the phase, on ±2w₀ around each spot. The spread is the standard "
        "deviation of the 25 powers over their mean.\n"
    )
    return ["### Design\n", caption, *lines, ""]


def figure(E):
    """Focal region of the Gaussian beam, x–z map, on-axis intensity and Gouy phase, both SLM–lens distances."""
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for L, color in zip(L_SLM, ("C0", "C1"), strict=True):
        num, u = scan(E, L)
        c = len(u) // 2
        if L == F:
            near = np.abs(u) <= 4 * W0
            extent = [Z[0] / ZR, Z[-1] / ZR, u[near][0] / W0, u[near][-1] / W0]
            ax[0].imshow(np.abs(num[:, c, near]).T ** 2, extent=extent, aspect="auto", origin="lower", cmap="bone")
        on_axis, ref = num[:, c, c], analytic(np.zeros(1), np.zeros(1), Z, L)[:, 0, 0]
        label = f"L = {L * 100:.0f} cm"
        ax[1].plot(Z / ZR, np.abs(on_axis) ** 2 * 1e-4, ".", color=color, ms=4, label=f"fourierslm, {label}")
        ax[1].plot(Z / ZR, np.abs(ref) ** 2 * 1e-4, "-", color=color, lw=1, label=f"analytic, {label}")
        ax[2].plot(Z / ZR, np.unwrap(np.angle(on_axis)), ".", color=color, ms=4)
        ax[2].plot(Z / ZR, np.unwrap(np.angle(ref)), "-", color=color, lw=1)
    ax[0].plot(Z / ZR, np.sqrt(1 + (Z / ZR) ** 2), "w--", lw=1, label="analytic w(z)")
    ax[0].plot(Z / ZR, -np.sqrt(1 + (Z / ZR) ** 2), "w--", lw=1)
    ax[0].set(xlabel="z / z_R", ylabel="x / w₀", title="intensity, L = f", ylim=extent[2:])
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].set(xlabel="z / z_R", ylabel="on-axis intensity [W/cm²]")
    ax[1].legend(fontsize=7)
    ax[2].set(xlabel="z / z_R", ylabel="on-axis phase [rad]")
    fig.tight_layout()
    fig.savefig(FIGS / "gaussian.png", dpi=150)


if __name__ == "__main__":
    main()
