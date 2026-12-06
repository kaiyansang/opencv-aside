#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int main()
{
    const cv::Mat reference = cv::imread("images/reference.jpg");
    cv::Mat searchImage = cv::imread("images/search.jpg");
    if (reference.empty() || searchImage.empty()) {
        std::cerr << "Could not read images/reference.jpg or images/search.jpg\n";
        return 1;
    }

    cv::namedWindow("Select template", cv::WINDOW_NORMAL);
    cv::resizeWindow("Select template", 1000, 700);
    const cv::Rect roi = cv::selectROI("Select template", reference);
    cv::destroyWindow("Select template");
    if (roi.empty()) {
        return 0;
    }

    const cv::Mat templ = reference(roi);
    if (templ.cols > searchImage.cols || templ.rows > searchImage.rows) {
        std::cerr << "Template is larger than the search image\n";
        return 1;
    }

    cv::Mat scores;
    cv::matchTemplate(searchImage, templ, scores, cv::TM_CCOEFF_NORMED);

    double bestScore;
    cv::Point topLeft;
    cv::minMaxLoc(scores, nullptr, &bestScore, nullptr, &topLeft);

    const cv::Rect box(topLeft.x, topLeft.y, templ.cols, templ.rows);
    const double centerX = box.x + box.width / 2.0;
    const double centerY = box.y + box.height / 2.0;
    std::cout << "Score = " << bestScore << '\n';
    std::cout << "Center (px) = (" << centerX << ", " << centerY << ")\n";

    cv::rectangle(searchImage, box, cv::Scalar(0, 255, 0), 3);
    cv::namedWindow("Match result", cv::WINDOW_NORMAL);
    cv::resizeWindow("Match result", 1000, 700);
    cv::imshow("Match result", searchImage);
    cv::waitKey(0);
    return 0;
}