#define NOMINMAX
#include <windows.h>
#include <MvCameraControl.h>
#include <MvErrorDefine.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

void check_mvs(int result, const std::string& operation)
{
    if (result != MV_OK) {
        char code[16];
        std::snprintf(code, sizeof(code), "0x%08X", static_cast<unsigned>(result));
        throw std::runtime_error(operation + " failed: " + code);
    }
}

struct CameraSession {
    void* handle = nullptr;
    bool initialized = false;
    bool opened = false;
    bool grabbing = false;

    ~CameraSession()
    {
        if (grabbing) MV_CC_StopGrabbing(handle);
        if (opened) MV_CC_CloseDevice(handle);
        if (handle) MV_CC_DestroyHandle(handle);
        if (initialized) MV_CC_Finalize();
    }
};

float read_fixed_exposure(void* camera)
{
    MVCC_ENUMVALUE mode{};
    check_mvs(MV_CC_GetEnumValue(camera, "ExposureAuto", &mode), "Read ExposureAuto");
    if (mode.nCurValue != MV_EXPOSURE_AUTO_MODE_OFF) {
        throw std::runtime_error("ExposureAuto is not Off");
    }

    MVCC_FLOATVALUE exposure{};
    check_mvs(MV_CC_GetFloatValue(camera, "ExposureTime", &exposure), "Read ExposureTime");
    if (!std::isfinite(exposure.fCurValue) || exposure.fCurValue <= 0) {
        throw std::runtime_error("Invalid ExposureTime readback");
    }
    return exposure.fCurValue;
}

unsigned int read_stream_errors(void* camera, bool is_gige)
{
    if (is_gige) {
        MV_MATCH_INFO_NET_DETECT stats{};
        MV_ALL_MATCH_INFO query{MV_MATCH_TYPE_NET_DETECT, &stats, sizeof(stats)};
        check_mvs(MV_CC_GetAllMatchInfo(camera, &query), "Read GigE stream statistics");
        return stats.nLostFrameCount;
    }

    MV_MATCH_INFO_USB_DETECT stats{};
    MV_ALL_MATCH_INFO query{MV_MATCH_TYPE_USB_DETECT, &stats, sizeof(stats)};
    check_mvs(MV_CC_GetAllMatchInfo(camera, &query), "Read USB3 stream statistics");
    return stats.nErrorFrameCount;
}

cv::Mat to_image(void* camera, std::vector<unsigned char>& raw,
                 const MV_FRAME_OUT_INFO_EX& frame, cv::Mat& color)
{
    const auto type = frame.enPixelType;
    const bool mono = type == PixelType_Gvsp_Mono8;
    const bool bgr = type == PixelType_Gvsp_BGR8_Packed;
    const bool rgb = type == PixelType_Gvsp_RGB8_Packed;
    const bool bayer = type == PixelType_Gvsp_BayerRG8 ||
                       type == PixelType_Gvsp_BayerGR8 ||
                       type == PixelType_Gvsp_BayerGB8 ||
                       type == PixelType_Gvsp_BayerBG8;
    if (!mono && !bgr && !rgb && !bayer) {
        throw std::runtime_error("Use an uncompressed Bayer8, Mono8, RGB8 or BGR8 format");
    }

    const std::size_t pixels = static_cast<std::size_t>(frame.nWidth) * frame.nHeight;
    const std::size_t expected_bytes = pixels * ((bgr || rgb) ? 3u : 1u);
    if (pixels == 0 || frame.nFrameLen != expected_bytes || expected_bytes > raw.size()) {
        throw std::runtime_error("Frame bytes: expected " + std::to_string(expected_bytes) +
                                 ", got " + std::to_string(frame.nFrameLen));
    }

    if (mono || bgr) {
        return cv::Mat(frame.nHeight, frame.nWidth, mono ? CV_8UC1 : CV_8UC3, raw.data());
    }

    if (pixels > UINT_MAX / 3u) {
        throw std::runtime_error("Converted image is too large");
    }
    color.create(frame.nHeight, frame.nWidth, CV_8UC3);

    MV_CC_PIXEL_CONVERT_PARAM_EX convert{};
    convert.nWidth = frame.nWidth;
    convert.nHeight = frame.nHeight;
    convert.enSrcPixelType = type;
    convert.pSrcData = raw.data();
    convert.nSrcDataLen = frame.nFrameLen;
    convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
    convert.pDstBuffer = color.data;
    convert.nDstBufferSize = static_cast<unsigned int>(pixels * 3u);
    check_mvs(MV_CC_ConvertPixelTypeEx(camera, &convert), "Convert to BGR8");
    if (convert.nDstLen != convert.nDstBufferSize) {
        throw std::runtime_error("Wrong BGR8 byte count after conversion");
    }
    return color;
}

int main(int argc, char** argv)
{
    if (argc != 5) {
        std::cerr << "Usage: mvs_capture <frames> <exposure_us> <fps> <new_output_dir>\n";
        return 1;
    }

    int capture_index = 0;
    try {
        const int count = std::stoi(argv[1]);
        const float exposure_us = std::stof(argv[2]);
        const float fps = std::stof(argv[3]);
        const fs::path out = argv[4];
        if (count < 1 || !std::isfinite(exposure_us) || exposure_us <= 0 ||
            !std::isfinite(fps) || fps <= 0) {
            throw std::runtime_error("Frames, exposure and fps must be positive");
        }
        if (!fs::create_directories(out)) {
            throw std::runtime_error("Choose a new output directory");
        }

        CameraSession camera;
        check_mvs(MV_CC_Initialize(), "Initialize MVS");
        camera.initialized = true;

        MV_CC_DEVICE_INFO_LIST devices{};
        check_mvs(MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, &devices), "EnumDevices");
        if (devices.nDeviceNum != 1 || devices.pDeviceInfo[0] == nullptr) {
            throw std::runtime_error("Connect one GigE or USB3 camera. Found " +
                                     std::to_string(devices.nDeviceNum));
        }
        const bool is_gige = devices.pDeviceInfo[0]->nTLayerType == MV_GIGE_DEVICE;
        check_mvs(MV_CC_CreateHandle(&camera.handle, devices.pDeviceInfo[0]), "CreateHandle");
        void* h = camera.handle;
        check_mvs(MV_CC_OpenDevice(h, MV_ACCESS_Exclusive, 0), "OpenDevice");
        camera.opened = true;

        check_mvs(MV_CC_SetEnumValue(h, "TriggerMode", MV_TRIGGER_MODE_OFF),
                  "Set TriggerMode Off");
        check_mvs(MV_CC_SetEnumValue(h, "AcquisitionMode", MV_ACQ_MODE_CONTINUOUS),
                  "Set AcquisitionMode Continuous");
        check_mvs(MV_CC_SetEnumValue(h, "ExposureMode", MV_EXPOSURE_MODE_TIMED),
                  "Set ExposureMode Timed");
        check_mvs(MV_CC_SetEnumValue(h, "ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF),
                  "Set ExposureAuto Off");
        check_mvs(MV_CC_SetFloatValue(h, "ExposureTime", exposure_us), "Set ExposureTime");
        check_mvs(MV_CC_SetBoolValue(h, "AcquisitionFrameRateEnable", true),
                  "Enable AcquisitionFrameRate");
        check_mvs(MV_CC_SetFloatValue(h, "AcquisitionFrameRate", fps), "Set AcquisitionFrameRate");
        const float before_us = read_fixed_exposure(h);

        MVCC_INTVALUE_EX payload{};
        check_mvs(MV_CC_GetIntValueEx(h, "PayloadSize", &payload), "Get PayloadSize");
        if (payload.nCurValue <= 0 || payload.nCurValue > UINT_MAX) {
            throw std::runtime_error("Invalid PayloadSize");
        }
        std::vector<unsigned char> raw(static_cast<unsigned int>(payload.nCurValue));
        cv::Mat color;

        check_mvs(MV_CC_SetImageNodeNum(h, 16), "Set 16 SDK buffers");
        check_mvs(MV_CC_SetGrabStrategy(h, MV_GrabStrategy_OneByOne), "Set strategy OneByOne");

        std::ofstream csv(out / "frames.csv");
        csv.exceptions(std::ios::badbit | std::ios::failbit);
        csv << "index,frame_num,device_ticks,host_elapsed_us,width,height,"
               "pixel_type,frame_bytes,lost_packets,file\n";
        std::cout << (is_gige ? "GigE" : "USB3") << " exposure_us=" << before_us
                  << " requested_fps=" << fps << std::endl;

        check_mvs(MV_CC_StartGrabbing(h), "StartGrabbing");
        camera.grabbing = true;

        const auto started = Clock::now();
        auto first_time = started;
        auto last_time = started;
        MV_FRAME_OUT_INFO_EX first{};
        unsigned int previous_num = 0;
        std::uint64_t previous_ticks = 0;

        for (int i = 0; i < count; ++i) {
            capture_index = i + 1;
            MV_FRAME_OUT_INFO_EX frame{};
            check_mvs(MV_CC_GetOneFrameTimeout(h, raw.data(),
                          static_cast<unsigned int>(raw.size()), &frame, 3000),
                      "GetOneFrameTimeout");
            last_time = Clock::now();

            const std::uint64_t ticks =
                (static_cast<std::uint64_t>(frame.nDevTimeStampHigh) << 32) |
                frame.nDevTimeStampLow;
            if (frame.nLostPacket != 0) {
                throw std::runtime_error("Lost packets in frame " +
                                         std::to_string(frame.nFrameNum));
            }

            if (i == 0) {
                first = frame;
                first_time = last_time;
            } else {
                if (frame.nFrameNum != previous_num + 1u) {
                    throw std::runtime_error("Frame number gap: " +
                        std::to_string(previous_num) + " -> " +
                        std::to_string(frame.nFrameNum));
                }
                if (ticks <= previous_ticks) {
                    throw std::runtime_error("Device timestamp failed to increase: " +
                        std::to_string(previous_ticks) + " -> " + std::to_string(ticks));
                }
                if (frame.nWidth != first.nWidth || frame.nHeight != first.nHeight ||
                    frame.enPixelType != first.enPixelType) {
                    throw std::runtime_error("Image dimensions or pixel format changed");
                }
            }

            char name[32];
            std::snprintf(name, sizeof(name), "frame_%06d.bmp", capture_index);
            const cv::Mat image = to_image(h, raw, frame, color);
            if (!cv::imwrite((out / name).string(), image)) {
                throw std::runtime_error(std::string("Could not write ") + name);
            }

            const auto host_us = std::chrono::duration_cast<std::chrono::microseconds>(
                last_time - started).count();
            csv << capture_index << ',' << frame.nFrameNum << ',' << ticks << ',' << host_us
                << ',' << frame.nWidth << ',' << frame.nHeight << ','
                << static_cast<unsigned>(frame.enPixelType) << ',' << frame.nFrameLen
                << ',' << frame.nLostPacket << ',' << name << '\n';
            previous_num = frame.nFrameNum;
            previous_ticks = ticks;

            if (capture_index % 100 == 0 || capture_index == count) {
                std::cout << "Saved " << capture_index << '/' << count << std::endl;
            }
        }

        capture_index = 0;
        const unsigned int errors = read_stream_errors(h, is_gige);
        check_mvs(MV_CC_StopGrabbing(h), "StopGrabbing");
        camera.grabbing = false;
        const float after_us = read_fixed_exposure(h);
        csv.close();

        std::cout << "stream_errors=" << errors << " exposure_us_before=" << before_us
                  << " exposure_us_after=" << after_us << '\n';
        if (errors != 0 || before_us != after_us) {
            throw std::runtime_error("Stream had frame errors or ExposureTime changed");
        }

        const double seconds = std::chrono::duration<double>(last_time - first_time).count();
        const double observed_fps = seconds > 0 ? (count - 1) / seconds : 0;
        std::cout << "CAPTURE PASS frames=" << count << " size=" << first.nWidth << 'x'
                  << first.nHeight << " observed_fps=" << observed_fps << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "CAPTURE FAIL";
        if (capture_index > 0) std::cerr << " at capture index " << capture_index;
        std::cerr << ": " << e.what() << '\n';
        return 1;
    }
}