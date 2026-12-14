#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "gpu.h"

namespace {

struct Options {
  std::string input_path;
  std::string output_path;
  std::string mode = "coalesced";
};

void PrintHelp() {
  std::cout << "Usage: submission --input FILE --output FILE [--mode MODE]\n"
            << "Mode: coalesced (default) or noncoalesced.\n"
            << "Input: positive N and alpha, followed by N pairs x y.\n"
            << "Output: N rows of x+y, alpha*x+y and max(0,x).\n";
}

bool ReadOptions(int argc, char* argv[], Options& options) {
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 == argc) {
      return false;
    }
    const std::string flag = argv[i];
    if (flag == "--input") {
      options.input_path = argv[i + 1];
    } else if (flag == "--output") {
      options.output_path = argv[i + 1];
    } else if (flag == "--mode") {
      options.mode = argv[i + 1];
    } else {
      return false;
    }
  }
  return !options.input_path.empty() && !options.output_path.empty() &&
         (options.mode == "coalesced" || options.mode == "noncoalesced");
}

bool ReadFloat(std::istream& file, float& value) {
  std::string token;
  if (!(file >> token)) {
    return false;
  }
  char* end = nullptr;
  value = std::strtof(token.c_str(), &end);
  return end == token.c_str() + token.size() && std::isfinite(value);
}

bool ReadInput(const std::string& path, Input& input) {
  std::ifstream file(path);
  int size = 0;
  if (!(file >> size) || size <= 0 || !std::isspace(file.peek()) ||
      !ReadFloat(file, input.alpha)) {
    return false;
  }

  std::vector<float> y;
  for (int i = 0; i < size; ++i) {
    float x_value = 0.0f;
    float y_value = 0.0f;
    if (!ReadFloat(file, x_value) || !ReadFloat(file, y_value)) {
      return false;
    }
    input.values.push_back(x_value);
    y.push_back(y_value);
  }
  file >> std::ws;
  if (!file.eof() || file.bad()) {
    return false;
  }
  input.size = input.values.size();
  input.values.insert(input.values.end(), y.begin(), y.end());
  return true;
}

bool WriteOutput(const std::string& path, const std::vector<float>& output,
                 std::size_t size) {
  std::ofstream file(path);
  file << std::setprecision(9);
  for (std::size_t i = 0; i < size && file; ++i) {
    const float sum = output[i];
    const float saxpy = output[size + i];
    const float relu = output[2 * size + i];
    file << sum << ' ' << saxpy << ' ' << relu << '\n';
  }
  file.close();
  return !file.fail();
}

void PrintTimings(const GpuResult& result) {
  std::cout << "allocation_ms=" << result.allocation_ms
            << " h2d_ms=" << result.h2d_ms
            << " kernels_ms=" << result.kernels_ms
            << " d2h_ms=" << result.d2h_ms << " total_ms=" << result.total_ms
            << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }

  try {
    Options options;
    if (!ReadOptions(argc, argv, options)) {
      std::cerr << "Invalid arguments. See --help.\n";
      return 2;
    }
    Input input;
    if (!ReadInput(options.input_path, input)) {
      std::cerr << "Invalid input file " << options.input_path
                << ". Expected positive N, alpha and N pairs x y.\n";
      return 2;
    }
    const auto result = RunOnGpu(input, options.mode == "noncoalesced");
    if (!WriteOutput(options.output_path, result.values, input.size)) {
      std::cerr << "Cannot write output file " << options.output_path << '\n';
      return 1;
    }
    PrintTimings(result);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
