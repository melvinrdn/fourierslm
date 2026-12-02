### Accuracy

Gaussian beam of radius 1.2 mm on 8 µm pixels, 1030 nm, f = 50 cm, so w₀ = 137 µm and z_R = 5.7 cm. Largest difference with the analytic beam over a window of ±3w₀, relative to the peak. The row against the FFT is the difference between the two methods on the same samples.

| SLM | SLM–lens distance | method | precision | planes | error |
|---|---|---|---|---|---|
| 1200 × 1200 | 50 cm | `focus`, FFT | complex128 | back focal plane | 3.1e-08 |
| 1200 × 1200 | 50 cm | `MatrixFourierTransform`, samples of 2 µm | complex128 | back focal plane | 3.1e-08 |
| 1200 × 1200 | 50 cm | `focus`, FFT | complex64 | back focal plane | 1.5e-07 |
| 1200 × 1200 | 50 cm | `MatrixFourierTransform`, samples of 2 µm | complex64 | back focal plane | 6.3e-07 |
| 1200 × 1200 | 50 cm | `MatrixFourierTransform` against the FFT | complex128 | back focal plane | 6.0e-16 |
| 1200 × 1200 | 50 cm | `focus`, then `free` on ±2.5 mm | complex128 | z from −4 z_R to 4 z_R | 1.1e-06 |
| 1920 × 1200 | 50 cm | `focus`, FFT | complex128 | back focal plane | 1.5e-08 |
| 1920 × 1200 | 50 cm | `focus`, matrix FT, samples of 2 µm | complex128 | back focal plane | 1.5e-08 |
| 1200 × 1200 | 30 cm | `focus`, FFT | complex128 | back focal plane | 3.1e-08 |
| 1200 × 1200 | 30 cm | `MatrixFourierTransform`, samples of 2 µm | complex128 | back focal plane | 3.1e-08 |
| 1200 × 1200 | 30 cm | `focus`, FFT | complex64 | back focal plane | 1.7e-07 |
| 1200 × 1200 | 30 cm | `MatrixFourierTransform`, samples of 2 µm | complex64 | back focal plane | 2.8e-06 |
| 1200 × 1200 | 30 cm | `MatrixFourierTransform` against the FFT | complex128 | back focal plane | 1.1e-15 |
| 1200 × 1200 | 30 cm | `focus`, then `free` on ±2.5 mm | complex128 | z from −4 z_R to 4 z_R | 1.2e-06 |
| 1920 × 1200 | 30 cm | `focus`, FFT | complex128 | back focal plane | 1.5e-08 |
| 1920 × 1200 | 30 cm | `focus`, matrix FT, samples of 2 µm | complex128 | back focal plane | 1.5e-08 |

### Speed

Time of one call of `focus` in complex128, the shortest of three, by one FFT of N × N and by the matrix FT with its kernels built in the call. The focal samples are the grid of `focus_grid` for pads of 1, 2 and 4, and windows of a quarter and a sixteenth of its side. An FFT takes a time proportional to N²·log₂N and the matrix FT to its number of operations, len(y)·len(X)·(len(Y) + len(x)) in the cheaper order. The ratio of the two constants is 18 here, from 15 to 24 for half of the cases. `focus` takes the FFT when 15·N²·log₂N is below the operations of the matrix FT, the low side of that range. That choice is the faster one in 26 of the 27 cases, and takes at most 8 % longer than the other.

| SLM | side N of the FFT | focal samples | FFT [ms] | matrix FT [ms] | `focus` takes |
|---|---|---|---|---|---|
| 1024 × 1024 | 1024 | 1024 × 1024 | 13.2 | 93.4 | FFT |
| 1024 × 1024 | 1024 | 257 × 257 | 7.7 | 16.9 | FFT |
| 1024 × 1024 | 1024 | 65 × 65 | 8.0 | 4.1 | matrix FT |
| 1024 × 1024 | 2048 | 1024 × 1024 | 41.3 | 76.6 | FFT |
| 1024 × 1024 | 2048 | 257 × 257 | 33.3 | 16.8 | matrix FT |
| 1024 × 1024 | 2048 | 65 × 65 | 35.2 | 4.1 | matrix FT |
| 1024 × 1024 | 4096 | 1024 × 1024 | 141.4 | 76.9 | matrix FT |
| 1024 × 1024 | 4096 | 257 × 257 | 127.2 | 17.1 | matrix FT |
| 1024 × 1024 | 4096 | 65 × 65 | 129.5 | 3.9 | matrix FT |
| 1920 × 1200 | 1920 | 1920 × 1920 | 55.7 | 304.3 | FFT |
| 1920 × 1200 | 1920 | 481 × 481 | 26.0 | 60.2 | FFT |
| 1920 × 1200 | 1920 | 121 × 121 | 25.9 | 13.9 | matrix FT |
| 1920 × 1200 | 3840 | 1920 × 1920 | 154.0 | 311.6 | FFT |
| 1920 × 1200 | 3840 | 481 × 481 | 118.9 | 54.3 | matrix FT |
| 1920 × 1200 | 3840 | 121 × 121 | 132.5 | 13.4 | matrix FT |
| 1920 × 1200 | 7680 | 1920 × 1920 | 566.6 | 312.6 | matrix FT |
| 1920 × 1200 | 7680 | 481 × 481 | 558.2 | 57.9 | matrix FT |
| 1920 × 1200 | 7680 | 121 × 121 | 532.7 | 22.7 | matrix FT |
| 2048 × 2048 | 2048 | 2048 × 2048 | 67.6 | 567.8 | FFT |
| 2048 × 2048 | 2048 | 513 × 513 | 41.3 | 97.8 | FFT |
| 2048 × 2048 | 2048 | 129 × 129 | 44.2 | 21.3 | matrix FT |
| 2048 × 2048 | 4096 | 2048 × 2048 | 182.1 | 637.8 | FFT |
| 2048 × 2048 | 4096 | 513 × 513 | 149.0 | 92.8 | matrix FT |
| 2048 × 2048 | 4096 | 129 × 129 | 150.8 | 24.6 | matrix FT |
| 2048 × 2048 | 8192 | 2048 × 2048 | 670.4 | 622.4 | FFT |
| 2048 × 2048 | 8192 | 513 × 513 | 639.7 | 92.0 | matrix FT |
| 2048 × 2048 | 8192 | 129 × 129 | 633.7 | 23.8 | matrix FT |

### Design

`design` with `method="weighted"` and 30 iterations, for a 5 × 5 array of Gaussian spots of radius w₀, 1 mm apart, from the beam of the accuracy table on the 1920 × 1200 panel. The powers are those of the field that `focus` gives for the phase, on ±2w₀ around each spot. The spread is the standard deviation of the 25 powers over their mean.

| focal grid | method | time per iteration [ms] | power in the spots | spread of their powers |
|---|---|---|---|---|
| `focus_grid`, pad 1, 1920 × 1920 | FFT | 235 | 92 % | 0.7 % |
| ±3 mm in samples of 10 µm, 601 × 601 | matrix FT | 155 | 92 % | 1.7 % |

