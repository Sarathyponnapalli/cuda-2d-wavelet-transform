# 2D Haar Wavelet Transform: Serial C++ and CUDA

A multi-level 2D discrete wavelet transform (DWT) and its inverse (IDWT) using Haar wavelets, with optional hard or soft thresholding of the detail coefficients.

Course project for ECE 6360, GPU/Heterogeneous Programming, University of Houston, December 2022.

## Status

| Version | State |
|---|---|
| Serial C++ | Working. With thresholding off, it reconstructs the sample image and the three full-size images below exactly. |
| CUDA | In progress. It does not produce correct output yet, so no GPU timings are reported. |

## How it works

Each level turns every 2×2 block of pixels `[p q; r s]` into four values:

| Value | Formula | Meaning |
|---|---|---|
| `LL` | `(p + q + r + s) / 2` | Approximation |
| `HL` | `(p - q + r - s) / 2` | Horizontal difference |
| `LH` | `(p + q - r - s) / 2` | Vertical difference |
| `HH` | `(p - q - r + s) / 2` | Diagonal difference |

The four values go to four quadrants of the output, and the next level repeats the step on the approximation quadrant. The inverse applies the threshold to the detail values, then rebuilds each block from the smallest level up.

The serial program uses 5 levels and soft thresholding with a threshold of 100. These are set in `main`. Images whose sides are not multiples of 32 are padded before the transform and cropped back afterwards.

## Results

Serial version on the full-size `hereford` image, resized to 640×480 for display. Details in the coefficient image are brightened so they are visible:

| Wavelet coefficients | Reconstruction after soft thresholding |
|---|---|
| ![Wavelet coefficients](results/serial/hereford/Wavelet_Co_efficients.jpg) | ![Reconstructed image](results/serial/hereford/IDWT_Image.jpg) |

Serial timings, median of 11 runs, compiled with `-O2` on an Intel Core i7-11370H (one thread). Expect them to vary between runs:

| Image | Size | DWT | IDWT |
|---|---|---|---|
| hereford | 9999×7435 | 0.13 s | 0.17 s |
| bansberia | 12726×5604 | 0.13 s | 0.16 s |
| whirlpool | 11477×7965 | 0.17 s | 0.20 s |

These full-size images are not in the repository because of their size.

## Build and run

Requires a C++ compiler, `make`, `pkg-config` and OpenCV 4.

```bash
make -C src/serial
cd bin
./DWT_Serial ../images/jpg_format/hereford_512.jpg
```

The program opens two windows and needs a desktop session. Press any key in one of them to exit. It saves two images in the folder you run it from, which is `bin/` here:

- `Wavelet_Co_efficients.jpg`: the transform output, with the details brightened so they are visible
- `IDWT_Image.jpg`: the reconstructed image

## Layout

```
├── src/serial/   serial C++ version
├── src/cuda/     CUDA version (in progress)
├── bin/          compiled program and its output, created by make (not in git)
├── images/       sample input image
└── results/      saved output images
```
