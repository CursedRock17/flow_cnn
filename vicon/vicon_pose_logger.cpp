// Minimal Vicon DataStream SDK 1.12 pose logger for host-reception timestamps.
// Build: see "Laptop: Vicon SDK and logger" in the flow_cnn README.
#include "DataStreamClient.h"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

using namespace ViconDataStreamSDK::CPP;
static volatile std::sig_atomic_t keep_running = 1;
static void stop_handler(int) { keep_running = 0; }

static std::int64_t unix_ns_now() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}
static std::int64_t monotonic_ns_now() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  if (argc != 5 && argc != 7) {
    std::cerr << "Usage: " << argv[0]
              << " HOST:PORT SUBJECT SEGMENT OUTPUT.csv [SUBJECT2 SEGMENT2]\n";
    return 2;
  }
  const std::string host = argv[1], subject = argv[2], segment = argv[3];
  const bool two_objects = argc == 7;
  const std::string subject2 = two_objects ? argv[5] : "";
  const std::string segment2 = two_objects ? argv[6] : "";
  std::ifstream existing(argv[4]);
  if (existing.good()) {
    std::cerr << "Output already exists; choose a new filename\n";
    return 1;
  }
  std::ofstream file(argv[4], std::ios::out | std::ios::trunc);
  if (!file) { std::cerr << "Cannot open output file\n"; return 1; }
  file << "host_receive_unix_ns,host_receive_monotonic_ns,vicon_frame_number,"
       << "hardware_frame_number,frame_rate_hz,vicon_latency_s,"
       << "x_mm,y_mm,z_mm,qx,qy,qz,qw,pose_occluded,pose_valid";
  if (two_objects) {
    file << ",subject2,segment2,x2_mm,y2_mm,z2_mm,qx2,qy2,qz2,qw2,"
            "pose2_occluded,pose2_valid";
  }
  file << '\n';
  file << std::setprecision(17);

  std::signal(SIGINT, stop_handler);
  std::signal(SIGTERM, stop_handler);
  Client client;
  client.SetConnectionTimeout(1000);
  std::cerr << "Connecting to " << host << "...\n";
  if (client.Connect(host).Result != Result::Success) {
    std::cerr << "Connection failed\n";
    return 1;
  }
  if (client.EnableSegmentData().Result != Result::Success) {
    std::cerr << "Failed to enable segment data\n";
    client.Disconnect();
    return 1;
  }
  client.SetStreamMode(StreamMode::ServerPush);
  client.SetAxisMapping(Direction::Forward, Direction::Left, Direction::Up);
  std::cerr << "Logging " << subject << "/" << segment
            << " to " << argv[4] << "; Ctrl+C to stop.\n";
  if (two_objects) {
    std::cerr << "Also logging " << subject2 << "/" << segment2
              << " in the same frame rows\n";
  }
  // Quote object names so commas and quotes remain valid CSV.
  const auto csv_name = [](const std::string& name) {
    std::string escaped = "\"";
    for (char c : name) { if (c == '\"') escaped += '\"'; escaped += c; }
    return escaped + "\"";
  };
  std::uint64_t n = 0;
  while (keep_running) {
    if (client.GetFrame().Result != Result::Success) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      continue;
    }
    const auto unix_ns = unix_ns_now();
    const auto mono_ns = monotonic_ns_now();
    const auto frame = client.GetFrameNumber();
    const auto hardware = client.GetHardwareFrameNumber();
    const auto rate = client.GetFrameRate();
    const auto latency = client.GetLatencyTotal();
    const auto pos = client.GetSegmentGlobalTranslation(subject, segment);
    const auto quat = client.GetSegmentGlobalRotationQuaternion(subject, segment);
    const bool valid = pos.Result == Result::Success &&
                       quat.Result == Result::Success;
    const bool occluded = !valid || pos.Occluded || quat.Occluded;
    file << unix_ns << ',' << mono_ns << ',' << frame.FrameNumber << ','
         << hardware.HardwareFrameNumber << ',' << rate.FrameRateHz << ','
         << latency.Total << ',';
    if (valid) {
      file << pos.Translation[0] << ',' << pos.Translation[1] << ','
           << pos.Translation[2] << ',' << quat.Rotation[0] << ','
           << quat.Rotation[1] << ',' << quat.Rotation[2] << ','
           << quat.Rotation[3] << ',';
    } else {
      file << ",,,,,,,";
    }
    file << (occluded ? 1 : 0) << ',' << (valid ? 1 : 0);
    if (two_objects) {
      // GetFrame is called once above: both objects use the same SDK frame.
      const auto pos2 = client.GetSegmentGlobalTranslation(subject2, segment2);
      const auto quat2 = client.GetSegmentGlobalRotationQuaternion(subject2, segment2);
      const bool valid2 = pos2.Result == Result::Success &&
                          quat2.Result == Result::Success;
      const bool occluded2 = !valid2 || pos2.Occluded || quat2.Occluded;
      file << ',' << csv_name(subject2) << ',' << csv_name(segment2) << ',';
      if (valid2) {
        file << pos2.Translation[0] << ',' << pos2.Translation[1] << ','
             << pos2.Translation[2] << ',' << quat2.Rotation[0] << ','
             << quat2.Rotation[1] << ',' << quat2.Rotation[2] << ','
             << quat2.Rotation[3] << ',';
      } else {
        file << ",,,,,,,";
      }
      file << (occluded2 ? 1 : 0) << ',' << (valid2 ? 1 : 0);
    }
    file << '\n';
    if (++n % 100 == 0) {
      file.flush();
      std::cerr << "Saved " << n << " frames\n";
    }
  }
  file.flush();
  client.Disconnect();
  std::cerr << "Finished: " << n << " frames\n";
  return 0;
}
