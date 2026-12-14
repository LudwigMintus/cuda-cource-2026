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
  std::string mode = "tiled";
};

void PrintHelp() {
  std::cout << "Usage: submission --input FILE --output FILE [--mode MODE]\n"
            << "Mode: naive or tiled (default).\n"
            << "Input: positive M K N, then A (M x K) and B (K x N) by rows.\n"
            << "Output: M N, then C (M x N) by rows.\n";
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
         (options.mode == "naive" || options.mode == "tiled");
}

bool ReadSize(std::istream& file, std::size_t& size) {
  int value = 0;
  if (!(file >> value) || value <= 0 || !std::isspace(file.peek())) {
    return false;
  }
  size = static_cast<std::size_t>(value);
  return true;
}

bool ReadMatrix(std::istream& file, std::size_t size,
                std::vector<float>& matrix) {
  std::string token;
  for (std::size_t i = 0; i < size; ++i) {
    if (!(file >> token)) {
      return false;
    }
    char* end = nullptr;
    const float value = std::strtof(token.c_str(), &end);
    if (end != token.c_str() + token.size() || !std::isfinite(value)) {
      return false;
    }
    matrix.push_back(value);
  }
  return true;
}

bool ReadInput(const std::string& path, Input& input) {
  std::ifstream file(path);
  Shape& shape = input.shape;
  if (!ReadSize(file, shape.m) || !ReadSize(file, shape.k) ||
      !ReadSize(file, shape.n)) {
    return false;
  }
  if (!ReadMatrix(file, shape.m * shape.k, input.a) ||
      !ReadMatrix(file, shape.k * shape.n, input.b)) {
    return false;
  }
  file >> std::ws;
  return file.eof() && !file.bad();
}

bool WriteOutput(const std::string& path, Shape shape,
                 const std::vector<float>& c) {
  std::ofstream file(path);
  file << shape.m << ' ' << shape.n << '\n' << std::setprecision(9);
  for (std::size_t row = 0; row < shape.m && file; ++row) {
    for (std::size_t col = 0; col < shape.n; ++col) {
      file << c[row * shape.n + col] << (col + 1 == shape.n ? '\n' : ' ');
    }
  }
  file.close();
  return !file.fail();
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
                << ". Expected positive M K N and both matrices.\n";
      return 2;
    }
    const auto c = MultiplyOnGpu(input, options.mode == "tiled");
    if (!WriteOutput(options.output_path, input.shape, c)) {
      std::cerr << "Cannot write output file " << options.output_path << '\n';
      return 1;
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
