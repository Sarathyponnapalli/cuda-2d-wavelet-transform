# 2D Haar Wavelet Transform in CUDA

A 5-level 2D Haar wavelet transform (DWT) and its inverse (IDWT) on the GPU, with hard or soft thresholding. On large images, the transform is **about 30× faster** than single-threaded C++, with identical output.

Course project for ECE 6360, GPU/Heterogeneous Programming, University of Houston.

## Results

`hereford` (9999×7435), soft thresholding, threshold 100. Original photo by [Diliff](#image-credits), CC BY-SA 3.0.

| Wavelet coefficients (brightened) | Reconstruction |
|---|---|
| ![Wavelet coefficients](results/cuda/hereford/DWT.jpg) | ![Reconstructed image](results/cuda/hereford/IDWT.jpg) |

## Theory

**One dimension.** The Haar wavelet is the simplest wavelet. It turns each pair of neighbouring values into a scaled average (low-pass, `L`) and a scaled difference (high-pass, `H`):

$$L = \frac{a + b}{\sqrt{2}} \qquad H = \frac{a - b}{\sqrt{2}}$$

**Two dimensions.** Applying this along the rows and then the columns turns each 2×2 square of pixels `[p q; r s]` into four values:

| Sub-band | Formula | Meaning | Responds to |
|---|---|---|---|
| `LL` | `(p + q + r + s) / 2` | Average | Overall brightness |
| `HL` | `(p - q + r - s) / 2` | Left minus right | Vertical edges |
| `LH` | `(p + q - r - s) / 2` | Top minus bottom | Horizontal edges |
| `HH` | `(p - q - r + s) / 2` | Diagonal difference | Diagonal detail |

For example, `[10 12; 14 16]` gives `LL` = 26, `HL` = -2, `LH` = -4 and `HH` = 0.

**Multiple levels.** Each sub-band fills one quadrant of the output. `LL` is a half-size version of the image, so the next level repeats the step on it. Two levels look like this:

```
 LL2 | HL2 |
 ----+---- |   HL1
 LH2 | HH2 |
 ----------+----------
           |
    LH1    |   HH1
           |
```

**Inverse.** The same four combinations rebuild the square exactly, starting from the smallest level:

```
p = (LL + HL + LH + HH) / 2      q = (LL - HL + LH - HH) / 2
r = (LL + HL - LH - HH) / 2      s = (LL - HL - LH + HH) / 2
```

**Thresholding.** In most photos, neighbouring pixels are similar, so most differences are close to zero. Removing the small ones changes the image little, which is the basis of wavelet denoising and compression. For a difference `d` and threshold `T`:

| Type | If \|d\| ≤ T | If \|d\| > T |
|---|---|---|
| Hard | 0 | `d` |
| Soft | 0 | `d` moved towards zero by `T` |

## Serial and parallel

- **Serial (C++):** processes the 2×2 squares one at a time.
- **Parallel (CUDA):** gives each square its own GPU thread. Squares don't overlap, so the threads are independent. CUDA runs the threads in groups called blocks, 8×8 threads each by default.

## Benchmark

| | Test machine |
|---|---|
| **GPU** | NVIDIA GeForce RTX 3060 Laptop, 3840 CUDA cores, 6 GB |
| **CPU** | Intel Core i7-11370H, 1 thread used |
| **Power mode** | Performance |
| **Software** | Ubuntu 24.04, CUDA 13.2, g++ 13.3 (`-O2`), OpenCV 4.6 |

DWT + IDWT with soft thresholding, median times:

| Image | Size | Serial | CUDA | Speedup |
|---|---|---|---|---|
| hereford | 9999×7435 | 280 ms | 8.6 ms | **33×** |
| bansberia | 12726×5604 | 267 ms | 8.3 ms | **32×** |
| M104 | 11472×6429 | 273 ms | 8.6 ms | **32×** |
| whirlpool | 11477×7965 | 339 ms | 10.3 ms | **32×** |

![Speedup by image size](results/benchmark/speedup_by_size.png)

![Speedup by filter](results/benchmark/speedup_by_filter.png)

![Time by block size](results/benchmark/block_size.png)

- This project measures raw computation: how fast the GPU runs the transform once the image is in its memory.
- Copying the image to the GPU and back takes about 22× longer than the transform, which lowers the speedup to 1.3–1.4×. This cost can be reduced with pinned memory, or by keeping the image on the GPU for several processing steps.

All measurements are in [`results/benchmark/`](results/benchmark/).

## Build and run

Requires an NVIDIA GPU, the CUDA toolkit, `make`, `pkg-config` and OpenCV 4.

```bash
make -C src/cuda
cd bin
./DWT_CUDA ../images/jpg_format/hereford_512.jpg 2 100 8
```

Arguments: image, filter (`0` none, `1` hard, `2` soft), threshold (0 or higher), and block size (optional, 1 to 32, default 8).

For the serial version, which always uses soft thresholding with threshold 100:

```bash
make -C src/serial
cd bin
./DWT_Serial ../images/jpg_format/hereford_512.jpg
```

Both print their timings, show the results in windows (press any key to close) and save them in the current folder.

## Image credits

| Image | Source | Author | License |
|---|---|---|---|
| hereford | [Hereford Cathedral Nave](https://commons.wikimedia.org/wiki/File:Hereford_Cathedral_Nave,_Herefordshire,_UK_-_Diliff.jpg) | Diliff | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| bansberia | [Entrance Hall Ruins, Bansberia Royal Estate](https://commons.wikimedia.org/wiki/File:Entrance_Hall_Ruins_-_Bansberia_Royal_Estate_-_Hooghly_-_2013-05-19_7501-7506.JPG) | Biswarup Ganguly | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| M104 | [Sombrero Galaxy](https://commons.wikimedia.org/wiki/File:M104_ngc4594_sombrero_galaxy_hi-res.jpg) | NASA/ESA and The Hubble Heritage Team (STScI/AURA) | Public domain |
| whirlpool | [Messier 51](https://commons.wikimedia.org/wiki/File:Messier51.jpg) | NASA, ESA, S. Beckwith (STScI) and The Hubble Heritage Team (STScI/AURA) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |

The images in this repository are resized, converted to grayscale or processed versions of these. They keep the license of the original.

## Limitations

Haar wavelet only, grayscale images only, and the image must fit in GPU memory (8 bytes per pixel).

## References

- A. Haar, "Zur Theorie der orthogonalen Funktionensysteme", *Mathematische Annalen* 69, 1910. [doi:10.1007/BF01456326](https://doi.org/10.1007/BF01456326)
- S. Mallat, "A theory for multiresolution signal decomposition: the wavelet representation", *IEEE TPAMI* 11(7), 1989. [doi:10.1109/34.192463](https://doi.org/10.1109/34.192463)
- D. Donoho, "De-noising by soft-thresholding", *IEEE Transactions on Information Theory* 41(3), 1995. [doi:10.1109/18.382009](https://doi.org/10.1109/18.382009)

## License

Code: [Apache License 2.0](LICENSE). Images: see [Image credits](#image-credits).
