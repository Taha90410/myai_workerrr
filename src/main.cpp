#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Options = std::unordered_map<std::string, std::string>;

void print_help() {
  std::cout
      << "Tiny decoder-only transformer\n\n"
      << "Usage:\n"
      << "  tiny_transformer train --text FILE --checkpoint FILE [options]\n"
      << "  tiny_transformer generate --checkpoint FILE --prompt TEXT [options]\n\n"
      << "Options:\n"
      << "  --load FILE          Continue training from a checkpoint\n"
      << "  --steps N            Training steps (default: 1000)\n"
      << "  --context N          Context window for a new model (default: 64)\n"
      << "  --lr FLOAT           Adam learning rate (default: 0.001)\n"
      << "  --tokens N           Bytes to generate (default: 100)\n"
      << "  --temperature FLOAT  Sampling temperature; 0 selects greedy (default: 0.8)\n"
      << "  --device cpu|cuda    Backend (default: cuda when compiled, otherwise cpu)\n"
      << "  help                 Show this message\n";
}

int parse_int(const Options& options, const std::string& key, int fallback) {
  const auto found = options.find(key);
  if (found == options.end()) return fallback;
  std::size_t consumed = 0;
  const int result = std::stoi(found->second, &consumed);
  if (consumed != found->second.size())
    throw std::invalid_argument("invalid integer for " + key);
  return result;
}

float parse_float(const Options& options, const std::string& key,
                  float fallback) {
  const auto found = options.find(key);
  if (found == options.end()) return fallback;
  std::size_t consumed = 0;
  const float result = std::stof(found->second, &consumed);
  if (consumed != found->second.size() || !std::isfinite(result))
    throw std::invalid_argument("invalid number for " + key);
  return result;
}

Options parse_options(int argc, char** argv, int first) {
  const std::vector<std::string> flags = {
      "--text", "--checkpoint", "--load", "--steps", "--context",
      "--lr", "--tokens", "--temperature", "--prompt", "--device"};
  Options options;
  for (int i = first; i < argc; ++i) {
    const std::string key = argv[i];
    if (std::find(flags.begin(), flags.end(), key) == flags.end())
      throw std::invalid_argument("unknown option: " + key);
    if (i + 1 >= argc)
      throw std::invalid_argument("missing value for " + key);
    if (!options.emplace(key, argv[++i]).second)
      throw std::invalid_argument("option specified more than once: " + key);
  }
  return options;
}

std::string required(const Options& options, const std::string& key) {
  const auto found = options.find(key);
  if (found == options.end() || found->second.empty())
    throw std::invalid_argument("missing required option " + key);
  return found->second;
}

std::string read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open text file: " + path);
  std::string content((std::istreambuf_iterator<char>(file)),
                      std::istreambuf_iterator<char>());
  if (!file.eof() && file.fail())
    throw std::runtime_error("failed while reading text file: " + path);
  return content;
}

tiny::Device select_device(const Options& options) {
  const auto found = options.find("--device");
  if (found == options.end())
    return tiny::cuda_compiled() ? tiny::Device::CUDA : tiny::Device::CPU;
  if (found->second == "cpu") return tiny::Device::CPU;
  if (found->second == "cuda") return tiny::Device::CUDA;
  throw std::invalid_argument("--device must be cpu or cuda");
}

void train(const Options& options, tiny::Device device) {
  const std::string text = read_file(required(options, "--text"));
  const std::vector<std::uint8_t> bytes = tiny::encode_bytes(text);
  const std::string destination = required(options, "--checkpoint");
  const int steps = parse_int(options, "--steps", 1000);
  const float learning_rate = parse_float(options, "--lr", 0.001f);
  if (steps < 1 || learning_rate <= 0.0f)
    throw std::invalid_argument("--steps and --lr must be positive");

  tiny::Transformer model = [&]() {
    const auto loaded = options.find("--load");
    if (loaded != options.end()) return tiny::Transformer::load(loaded->second);
    tiny::ModelConfig config;
    config.context = parse_int(options, "--context", config.context);
    return tiny::Transformer(config);
  }();
  tiny::initialize_device(device);
  model.train_output(bytes, steps, learning_rate, device);
  model.save(destination);
  std::cerr << "Saved checkpoint to " << destination << '\n';
}

void generate(const Options& options, tiny::Device device) {
  tiny::Transformer model = tiny::Transformer::load(required(options, "--checkpoint"));
  tiny::initialize_device(device);
  const std::string prompt = required(options, "--prompt");
  const int count = parse_int(options, "--tokens", 100);
  const float temperature = parse_float(options, "--temperature", 0.8f);
  if (count < 0 || temperature < 0.0f)
    throw std::invalid_argument("--tokens and --temperature cannot be negative");

  std::vector<std::uint8_t> context = tiny::encode_bytes(prompt);
  if (context.empty()) throw std::invalid_argument("--prompt must not be empty");
  std::vector<std::uint8_t> generated = context;
  std::mt19937 rng(std::random_device{}());
  for (int i = 0; i < count; ++i) {
    std::vector<float> scores = model.logits(context, device);
    std::uint8_t next = 0;
    if (temperature == 0.0f) {
      next = static_cast<std::uint8_t>(
          std::distance(scores.begin(),
                        std::max_element(scores.begin(), scores.end())));
    } else {
      const float maximum = *std::max_element(scores.begin(), scores.end());
      std::vector<double> probabilities(scores.size());
      for (std::size_t token = 0; token < scores.size(); ++token)
        probabilities[token] =
            std::exp((scores[token] - maximum) / temperature);
      std::discrete_distribution<int> sample(probabilities.begin(),
                                             probabilities.end());
      next = static_cast<std::uint8_t>(sample(rng));
    }
    generated.push_back(next);
    context.push_back(next);
    if (context.size() > static_cast<std::size_t>(model.config().context))
      context.erase(context.begin());
  }
  std::cout << tiny::decode_bytes(generated);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2 || std::string(argv[1]) == "help" ||
        std::string(argv[1]) == "--help") {
      print_help();
      return argc < 2 ? 2 : 0;
    }
    const std::string command = argv[1];
    const Options options = parse_options(argc, argv, 2);
    const tiny::Device device = select_device(options);
    if (command == "train") {
      train(options, device);
    } else if (command == "generate") {
      generate(options, device);
    } else {
      throw std::invalid_argument("unknown command: " + command);
    }
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
