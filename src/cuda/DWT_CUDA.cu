// Parallel implementation of the 2D DWT and its inverse using the Haar wavelet in CUDA
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

using namespace std;
using namespace cv;

// Shrinkage (thresholding) type
enum ShrinkageType
{
    NONE,  // no filter
    HARD,  // hard shrinkage
    SOFT   // soft shrinkage
};

//--------------------------------
// Stop with a message if a CUDA call failed
//--------------------------------
void check(cudaError_t status, const char *step)
{
    if (status != cudaSuccess)
    {
        cerr << "CUDA error (" << step << "): " << cudaGetErrorString(status) << endl;
        exit(1);
    }
}

//--------------------------------
// Soft shrinkage
//--------------------------------
__device__ float soft_shrink(float d, float T)
{
    return fabsf(d) > T ? copysignf(fabsf(d) - T, d) : 0.0f;
}
//--------------------------------
// Hard shrinkage
//--------------------------------
__device__ float hard_shrink(float d, float T)
{
    return fabsf(d) > T ? d : 0.0f;
}

//--------------------------------
// Sub-band names (L = low-pass / average, H = high-pass / difference)
// First letter: horizontal direction, second letter: vertical direction
//
//   LL | HL      LL: average (approximation)   HL: left minus right
//   ---+---      LH: top minus bottom          HH: diagonal difference
//   LH | HH
//
// Some books swap the names HL and LH.
//--------------------------------

//--------------------------------
// One level of the wavelet transform
// Each thread turns one 2x2 block of src into one LL, HL, LH and HH value
// stride: full row length of the image
// w, h:   size of each output sub-band
//--------------------------------
__global__ void haarDWT(const float *src, float *dst, int stride, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    const float *top = src + (size_t)(2 * y) * stride + 2 * x;
    const float *bottom = top + stride;

    float p = top[0], q = top[1];
    float r = bottom[0], s = bottom[1];

    float *upper = dst + (size_t)y * stride + x;
    float *lower = dst + (size_t)(y + h) * stride + x;

    upper[0] = 0.5f * (p + q + r + s);  // LL
    upper[w] = 0.5f * (p - q + r - s);  // HL
    lower[0] = 0.5f * (p + q - r - s);  // LH
    lower[w] = 0.5f * (p - q - r + s);  // HH
}

//--------------------------------
// One level of the inverse wavelet transform, with shrinkage of the details
//--------------------------------
__global__ void haarIDWT(const float *src, float *dst, int stride, int w, int h, ShrinkageType type, float T)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    const float *upper = src + (size_t)y * stride + x;
    const float *lower = src + (size_t)(y + h) * stride + x;

    float LL = upper[0], HL = upper[w];
    float LH = lower[0], HH = lower[w];

    if (type == HARD)
    {
        HL = hard_shrink(HL, T);
        LH = hard_shrink(LH, T);
        HH = hard_shrink(HH, T);
    }
    else if (type == SOFT)
    {
        HL = soft_shrink(HL, T);
        LH = soft_shrink(LH, T);
        HH = soft_shrink(HH, T);
    }

    float *top = dst + (size_t)(2 * y) * stride + 2 * x;
    float *bottom = top + stride;

    top[0] = 0.5f * (LL + HL + LH + HH);
    top[1] = 0.5f * (LL - HL + LH - HH);
    bottom[0] = 0.5f * (LL + HL - LH - HH);
    bottom[1] = 0.5f * (LL - HL - LH + HH);
}

//--------------------------------
// All levels; src is used as working space, so its contents are overwritten
//--------------------------------
void runDWT(float *src, float *dst, int width, int height, int levels, int blockSize)
{
    size_t pitch = width * sizeof(float);  // bytes per row
    for (int k = 1; k <= levels; k++)
    {
        int  w = width >> k, h = height >> k;
        dim3 blocks((w + blockSize - 1) / blockSize, (h + blockSize - 1) / blockSize);  // rounded up to cover the edges
        haarDWT<<<blocks, dim3(blockSize, blockSize)>>>(src, dst, width, w, h);
        // The next level only reads LL, so copy just that part
        check(cudaMemcpy2D(src, pitch, dst, pitch, w * sizeof(float), h, cudaMemcpyDeviceToDevice), "copy LL");
    }
    check(cudaDeviceSynchronize(), "DWT");  // wait until the GPU has finished
}

void runIDWT(float *src, float *dst, int width, int height, int levels, int blockSize, ShrinkageType type, float T)
{
    size_t pitch = width * sizeof(float);  // bytes per row
    for (int k = levels; k > 0; k--)
    {
        int  w = width >> k, h = height >> k;
        dim3 blocks((w + blockSize - 1) / blockSize, (h + blockSize - 1) / blockSize);  // rounded up to cover the edges
        haarIDWT<<<blocks, dim3(blockSize, blockSize)>>>(src, dst, width, w, h, type, T);
        // The rebuilt part is LL of the next level
        check(cudaMemcpy2D(src, pitch, dst, pitch, 2 * w * sizeof(float), 2 * h, cudaMemcpyDeviceToDevice), "copy LL");
    }
    check(cudaDeviceSynchronize(), "IDWT");
}

// Read a whole argument as a number; false for text such as "abc" or "7x"
bool readNumber(const char *text, float &value)
{
    char *end;
    value = strtof(text, &end);
    return end != text && *end == '\0' && isfinite(value);
}

// Size that fits in 640 x 640 and keeps the shape of the image
Size displaySize(const Mat &image)
{
    double scale = 640.0 / max(image.cols, image.rows);
    return Size(max(1, cvRound(image.cols * scale)), max(1, cvRound(image.rows * scale)));
}

int main(int argc, char *argv[])
{
    const int levels = 5;  // number of decomposition levels

    if (argc != 4 && argc != 5)
    {
        cerr << "Usage: " << argv[0] << " <image> <filter: 0 none, 1 hard, 2 soft> <threshold> [block size, default 8]" << endl;
        return 1;
    }
    float filter, threshold, blockSize = 8;  // threads per block = blockSize x blockSize
    if (!readNumber(argv[2], filter) || (filter != NONE && filter != HARD && filter != SOFT))
    {
        cerr << "Error: filter must be 0, 1 or 2" << endl;
        return 1;
    }
    if (!readNumber(argv[3], threshold) || threshold < 0)
    {
        cerr << "Error: threshold must be a number, 0 or higher" << endl;
        return 1;
    }
    if (argc == 5 && (!readNumber(argv[4], blockSize) || blockSize < 1 || blockSize > 32 || blockSize != (int)blockSize))
    {
        cerr << "Error: block size must be a whole number from 1 to 32 (CUDA allows 1024 threads per block)" << endl;
        return 1;
    }
    ShrinkageType type = (ShrinkageType)(int)filter;

    // Load image (OpenCV throws if it is over its size limit)
    Mat image;
    try
    {
        image = imread(argv[1], IMREAD_GRAYSCALE);
    }
    catch (const cv::Exception &e)
    {
        cerr << e.what() << endl;
    }
    if (image.empty())
    {
        cerr << "Error: could not read image: " << argv[1] << endl;
        return 1;
    }

    // Pad right and bottom so both sides are multiples of 2^levels
    int block = 1 << levels;
    int padRight = (block - image.cols % block) % block;
    int padBottom = (block - image.rows % block) % block;
    Mat src;
    copyMakeBorder(image, src, 0, padBottom, 0, padRight, BORDER_REPLICATE);
    src.convertTo(src, CV_32FC1);
    int    width = src.cols;
    int    height = src.rows;
    size_t bytes = (size_t)width * height * sizeof(float);

    // Allocate GPU memory for the image and the output
    float *d_src, *d_dst;
    check(cudaMalloc(&d_src, bytes), "allocating GPU memory for the image");
    check(cudaMalloc(&d_dst, bytes), "allocating GPU memory for the output");

    // Empty launches, so that loading the kernels is not part of the timing
    haarDWT<<<1, 1>>>(d_src, d_dst, 0, 0, 0);
    haarIDWT<<<1, 1>>>(d_src, d_dst, 0, 0, 0, NONE, 0);
    check(cudaDeviceSynchronize(), "loading kernels");

    Mat coeffs(height, width, CV_32FC1, Scalar(0));
    Mat reconstructed(height, width, CV_32FC1, Scalar(0));

    // Copy to the GPU
    auto start = chrono::steady_clock::now();
    check(cudaMemcpy(d_src, src.data, bytes, cudaMemcpyHostToDevice), "copy to GPU");
    double upload = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();

    // Wavelet transform
    start = chrono::steady_clock::now();
    runDWT(d_src, d_dst, width, height, levels, blockSize);
    double dwt = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();

    // Keep the coefficients, because the inverse overwrites them
    check(cudaMemcpy(coeffs.data, d_dst, bytes, cudaMemcpyDeviceToHost), "copy coefficients");

    // Inverse wavelet transform
    start = chrono::steady_clock::now();
    runIDWT(d_dst, d_src, width, height, levels, blockSize, type, threshold);
    double idwt = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();

    // Copy back from the GPU
    start = chrono::steady_clock::now();
    check(cudaMemcpy(reconstructed.data, d_src, bytes, cudaMemcpyDeviceToHost), "copy from GPU");
    double download = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();

    cudaFree(d_src);
    cudaFree(d_dst);

    cout << "Copy to GPU:   " << upload << " ms" << endl;
    cout << "DWT:           " << dwt << " ms" << endl;
    cout << "IDWT:          " << idwt << " ms" << endl;
    cout << "Copy from GPU: " << download << " ms" << endl;

    // Coefficient image: details are small, so brighten them; LL grows 2x per level, so scale it back
    Mat  coeffImage;
    Rect LLregion(0, 0, width >> levels, height >> levels);
    convertScaleAbs(coeffs, coeffImage, 2);
    convertScaleAbs(coeffs(LLregion), coeffImage(LLregion), 1.0 / (1 << levels));
    resize(coeffImage, coeffImage, displaySize(coeffImage));
    imwrite("DWT.jpg", coeffImage);
    imshow("CUDA - Wavelet Coefficients", coeffImage);

    // Remove the padding and convert back to 8-bit
    Mat result;
    reconstructed(Rect(0, 0, image.cols, image.rows)).convertTo(result, CV_8UC1);
    resize(result, result, displaySize(result));
    imwrite("IDWT.jpg", result);
    imshow("CUDA - Inverse Wavelet Transform", result);

    // Wait for a key press, then close the windows
    waitKey(0);
    destroyAllWindows();

    return 0;
}
