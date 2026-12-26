#include "opencv2/opencv.hpp"
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>

using namespace cv;
using namespace std;

// Shrinkage (thresholding) type
enum ShrinkageType
{
    NONE,  // no filter
    HARD,  // hard shrinkage
    SOFT   // soft shrinkage
};

//--------------------------------
// signum
//--------------------------------
float sgn(float x)
{
    float res = 0;
    if (x == 0)
    {
        res = 0;
    }
    if (x > 0)
    {
        res = 1;
    }
    if (x < 0)
    {
        res = -1;
    }
    return res;
}
//--------------------------------
// Soft shrinkage
//--------------------------------
float soft_shrink(float d, float T)
{
    float res;
    if (fabs(d) > T)
    {
        res = sgn(d) * (fabs(d) - T);
    }
    else
    {
        res = 0;
    }

    return res;
}
//--------------------------------
// Hard shrinkage
//--------------------------------
float hard_shrink(float d, float T)
{
    float res;
    if (fabs(d) > T)
    {
        res = d;
    }
    else
    {
        res = 0;
    }

    return res;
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
// Wavelet transform
// width and height must be multiples of 2^levels
// src is used as working space, so its contents are overwritten
//--------------------------------
void haarDWT(Mat &src, Mat &dst, int levels)
{
    assert(src.type() == CV_32FC1);
    assert(dst.type() == CV_32FC1);

    float LL, HL, LH, HH;
    int   width = src.cols;
    int   height = src.rows;

    for (int k = 0; k < levels; k++)
    {
        for (int y = 0; y < (height >> (k + 1)); y++)
        {
            for (int x = 0; x < (width >> (k + 1)); x++)
            {
                LL = (src.at<float>(2 * y, 2 * x) + src.at<float>(2 * y, 2 * x + 1) + src.at<float>(2 * y + 1, 2 * x) + src.at<float>(2 * y + 1, 2 * x + 1)) * 0.5;
                dst.at<float>(y, x) = LL;

                HL = (src.at<float>(2 * y, 2 * x) + src.at<float>(2 * y + 1, 2 * x) - src.at<float>(2 * y, 2 * x + 1) - src.at<float>(2 * y + 1, 2 * x + 1)) * 0.5;
                dst.at<float>(y, x + (width >> (k + 1))) = HL;

                LH = (src.at<float>(2 * y, 2 * x) + src.at<float>(2 * y, 2 * x + 1) - src.at<float>(2 * y + 1, 2 * x) - src.at<float>(2 * y + 1, 2 * x + 1)) * 0.5;
                dst.at<float>(y + (height >> (k + 1)), x) = LH;

                HH = (src.at<float>(2 * y, 2 * x) - src.at<float>(2 * y, 2 * x + 1) - src.at<float>(2 * y + 1, 2 * x) + src.at<float>(2 * y + 1, 2 * x + 1)) * 0.5;
                dst.at<float>(y + (height >> (k + 1)), x + (width >> (k + 1))) = HH;
            }
        }
        // The next level only reads LL, so copy just that part
        Rect LLregion(0, 0, width >> (k + 1), height >> (k + 1));
        dst(LLregion).copyTo(src(LLregion));
    }
}
//--------------------------------
// Inverse wavelet transform
// src is used as working space, so its contents are overwritten
//--------------------------------
void haarIDWT(Mat &src, Mat &dst, int levels, ShrinkageType SHRINKAGE_TYPE = NONE, float SHRINKAGE_T = 50)
{
    assert(src.type() == CV_32FC1);
    assert(dst.type() == CV_32FC1);

    float LL, HL, LH, HH;
    int   width = src.cols;
    int   height = src.rows;
    //--------------------------------
    // levels - number of decomposition levels
    //--------------------------------
    for (int k = levels; k > 0; k--)
    {
        for (int y = 0; y < (height >> k); y++)
        {
            for (int x = 0; x < (width >> k); x++)
            {
                LL = src.at<float>(y, x);
                HL = src.at<float>(y, x + (width >> k));
                LH = src.at<float>(y + (height >> k), x);
                HH = src.at<float>(y + (height >> k), x + (width >> k));

                // (shrinkage)
                switch (SHRINKAGE_TYPE)
                {
                case NONE:
                    break;
                case HARD:
                    HL = hard_shrink(HL, SHRINKAGE_T);
                    LH = hard_shrink(LH, SHRINKAGE_T);
                    HH = hard_shrink(HH, SHRINKAGE_T);
                    break;
                case SOFT:
                    HL = soft_shrink(HL, SHRINKAGE_T);
                    LH = soft_shrink(LH, SHRINKAGE_T);
                    HH = soft_shrink(HH, SHRINKAGE_T);
                    break;
                }

                //-------------------
                dst.at<float>(y * 2, x * 2) = 0.5 * (LL + HL + LH + HH);
                dst.at<float>(y * 2, x * 2 + 1) = 0.5 * (LL - HL + LH - HH);
                dst.at<float>(y * 2 + 1, x * 2) = 0.5 * (LL + HL - LH - HH);
                dst.at<float>(y * 2 + 1, x * 2 + 1) = 0.5 * (LL - HL - LH + HH);
            }
        }
        Mat C = src(Rect(0, 0, width >> (k - 1), height >> (k - 1)));  // copy to the next level
        Mat D = dst(Rect(0, 0, width >> (k - 1), height >> (k - 1)));  // copy to the next level
        D.copyTo(C);                                                   // copy to the next level
    }
}

// Size that fits in 640 x 640 and keeps the shape of the image
Size displaySize(const Mat &image)
{
    double scale = 640.0 / max(image.cols, image.rows);
    return Size(max(1, cvRound(image.cols * scale)), max(1, cvRound(image.rows * scale)));
}

int main(int argc, char *argv[])
{
    int           levels = 5;             // number of decomposition levels
    ShrinkageType SHRINKAGE_TYPE = SOFT;  // shrinkage type
    float         SHRINKAGE_T = 100;      // shrinkage threshold

    if (argc != 2)
    {
        cerr << "Usage: " << argv[0] << " <image>" << endl;
        return 1;
    }

    // Load image
    Mat image = imread(argv[1], IMREAD_GRAYSCALE);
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

    // Convert to float
    src.convertTo(src, CV_32FC1);
    // Allocate memory for wavelet transform
    Mat coeffs = Mat::zeros(src.size(), CV_32FC1);
    // Allocate memory for inverse wavelet transform
    Mat reconstructed = Mat::zeros(src.size(), CV_32FC1);

    // Start timer
    auto start = chrono::steady_clock::now();
    // Wavelet transform
    haarDWT(src, coeffs, levels);
    // Stop timer
    double dwt = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
    cout << "DWT:  " << dwt << " ms" << endl;

    // Make the coefficient image now, because the inverse overwrites coeffs
    // Details are small, so brighten them; LL grows 2x per level, so scale it back
    Mat  coeffImage;
    Rect LLregion(0, 0, src.cols >> levels, src.rows >> levels);
    convertScaleAbs(coeffs, coeffImage, 2);
    convertScaleAbs(coeffs(LLregion), coeffImage(LLregion), 1.0 / (1 << levels));

    // Start timer
    start = chrono::steady_clock::now();

    // Inverse wavelet transform
    haarIDWT(coeffs, reconstructed, levels, SHRINKAGE_TYPE, SHRINKAGE_T);

    // Stop timer
    double idwt = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
    cout << "IDWT: " << idwt << " ms" << endl;

    // Remove the padding and convert back to 8-bit
    Mat result;
    reconstructed(Rect(0, 0, image.cols, image.rows)).convertTo(result, CV_8UC1);

    // Resize, save and show the results
    resize(coeffImage, coeffImage, displaySize(coeffImage));
    imwrite("Wavelet_Co_efficients.jpg", coeffImage);
    imshow("Wavelet Co-efficients", coeffImage);

    resize(result, result, displaySize(result));
    imwrite("IDWT_Image.jpg", result);
    imshow("Inverse Wavelet Transform - Image", result);

    // Wait for a key press, then close the windows
    waitKey(0);
    destroyAllWindows();

    return 0;
}
