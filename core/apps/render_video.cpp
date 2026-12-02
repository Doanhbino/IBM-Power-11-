// Join the annotated recordings of a camera run (one per worker/shard) into one video per camera.
// Usage: render_video <run-directory>     writes <run-directory>/video-<camera>.avi (MJPG)
// Frames are ordered by the time their result was ready; the frame rate is the average result rate.
#include "rfdetr/video_merge.hpp"
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace {
struct Recording { std::filesystem::path video; std::vector<double> times; };

std::vector<double> read_times(const std::filesystem::path& csv) {
    std::ifstream stream(csv);
    std::string line;
    std::vector<double> times;
    std::getline(stream, line);  // header: video_frame,frame_id,completed_monotonic_s
    while (std::getline(stream, line)) {
        const auto comma = line.rfind(',');
        if (comma != std::string::npos) times.push_back(std::stod(line.substr(comma + 1)));
    }
    return times;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: render_video <run-directory>\n"; return 2; }
    try {
        const std::filesystem::path run(argv[1]);
        std::map<std::string, std::vector<Recording>> cameras;
        std::vector<std::filesystem::path> indexes;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(run))
            if (entry.path().extension() == ".csv" && entry.path().filename().string().rfind("annotated-", 0) == 0)
                indexes.push_back(entry.path());
        std::sort(indexes.begin(), indexes.end());
        for (const auto& index : indexes) {
            const auto id = index.stem().string().substr(10);
            const auto base = std::regex_replace(id, std::regex("-s[0-9]+$"), "");  // shards of one camera
            auto video = index; video.replace_extension(".avi");
            auto times = read_times(index);
            if (!times.empty()) cameras[base].push_back({video, std::move(times)});
        }
        if (cameras.empty()) { std::cerr << "no annotated recordings found (run with session.save_video=1)\n"; return 1; }
        for (const auto& [name, recordings] : cameras) {
            std::vector<std::vector<double>> times;
            std::vector<cv::VideoCapture> readers(recordings.size());
            double first = recordings[0].times[0], last = first;
            for (std::size_t i = 0; i < recordings.size(); ++i) {
                times.push_back(recordings[i].times);
                for (double t : recordings[i].times) { first = std::min(first, t); last = std::max(last, t); }
                if (!readers[i].open(recordings[i].video.string())) throw std::runtime_error("cannot open " + recordings[i].video.string());
            }
            const auto order = rfdetr::merge_order(times);
            const double fps = last > first && order.size() > 1 ? (order.size() - 1) / (last - first) : 10.0;
            const auto output = run / ("video-" + name + ".avi");
            cv::VideoWriter writer;
            std::size_t written = 0;
            for (const auto& item : order) {
                cv::Mat frame;
                if (!readers[item.source].read(frame) || frame.empty()) throw std::runtime_error("recording shorter than its index");
                if (!writer.isOpened() && !writer.open(output.string(), cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, frame.size()))
                    throw std::runtime_error("cannot open output video");
                writer.write(frame);
                ++written;
            }
            std::cout << output.string() << " frames=" << written << " fps=" << fps << " seconds=" << written / fps << '\n';
        }
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
