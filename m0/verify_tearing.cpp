#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

struct EdgeMeasurement {
    int max_row_step = 0;
    int center_x = -1;
};

EdgeMeasurement measure_edge(const cv::Mat& gray)
{
    constexpr int min_contrast = 60;
    const int left = gray.cols / 8;
    const int right = gray.cols - 1 - left;
    int previous_x = -1;
    EdgeMeasurement result;

    for (int y = 0; y < gray.rows; ++y) {
        const auto* row = gray.ptr<unsigned char>(y);
        if (row[right] - row[left] < min_contrast) {
            return {};
        }

        // 左边暗、右边亮，二分搜索这一行的黑白交界。
        const int threshold = (row[left] + row[right]) / 2;
        int lo = left;
        int hi = right;
        while (hi - lo > 1) {
            const int mid = lo + (hi - lo) / 2;
            if (row[mid] < threshold) lo = mid;
            else hi = mid;
        }

        if (previous_x >= 0) {
            result.max_row_step = std::max(result.max_row_step, std::abs(hi - previous_x));
        }
        if (y == gray.rows / 2) result.center_x = hi;
        previous_x = hi;
    }
    return result;
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "Usage: verify_tearing <capture_dir> <frames>\n";
        return 1;
    }

    try {
        const fs::path out = argv[1];
        const int count = std::stoi(argv[2]);
        if (count < 2) throw std::runtime_error("At least two images are required");

        constexpr int allowed_step_px = 4;
        int invalid = 0;
        int suspected = 0;
        int motion_pairs = 0;
        int previous_center = -1;
        int worst_step = 0;
        cv::Size size;

        for (int i = 0; i < count; ++i) {
            char name[32];
            std::snprintf(name, sizeof(name), "frame_%06d.bmp", i + 1);
            const cv::Mat gray = cv::imread((out / name).string(), cv::IMREAD_GRAYSCALE);
            if (i == 0) size = gray.size();

            const bool usable = gray.rows >= 2 && gray.cols >= 16 && gray.size() == size;
            const EdgeMeasurement edge = usable ? measure_edge(gray) : EdgeMeasurement{};
            if (edge.center_x < 0) {
                ++invalid;
                previous_center = -1;
                std::cerr << name << " invalid image size, file or target contrast\n";
                continue;
            }

            if (previous_center >= 0 &&
                std::abs(edge.center_x - previous_center) > allowed_step_px) {
                ++motion_pairs;
            }
            previous_center = edge.center_x;
            worst_step = std::max(worst_step, edge.max_row_step);
            if (edge.max_row_step > allowed_step_px) {
                ++suspected;
                std::cerr << name << " suspected tear: " << edge.max_row_step << " px\n";
            }
        }

        const bool pass = invalid == 0 && suspected == 0 && motion_pairs > 0;
        std::cout << (pass ? "EDGE PASS" : "EDGE FAIL") << " frames=" << count
                  << " invalid=" << invalid << " suspected=" << suspected
                  << " worst_step_px=" << worst_step << " moving_pairs=" << motion_pairs << '\n';
        return pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "EDGE FAIL: " << e.what() << '\n';
        return 1;
    }
}