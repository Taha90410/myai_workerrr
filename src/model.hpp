#pragma once

#include "backend.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tiny {

struct ModelConfig {
  int vocabulary = 256;
  int width = 64;
  int heads = 4;
  int layers = 2;
  int context = 64;
};

class Transformer {
 public:
  explicit Transformer(ModelConfig config);

  const ModelConfig& config() const { return config_; }
  std::vector<float> hidden(const std::vector<std::uint8_t>& tokens,
                            Device device) const;
  std::vector<float> logits(const std::vector<std::uint8_t>& tokens,
                            Device device) const;
  void train_output(const std::vector<std::uint8_t>& text, int steps,
                    float learning_rate, Device device);
  void save(const std::string& path) const;
  static Transformer load(const std::string& path);

 private:
  struct Block {
    std::vector<float> query, key, value, attention_out;
    std::vector<float> feed_forward_in, feed_forward_out;
    std::vector<float> norm1_scale, norm1_bias, norm2_scale, norm2_bias;
  };

  ModelConfig config_;
  std::vector<float> embeddings_, positions_, final_scale_, final_bias_;
  std::vector<Block> blocks_;
  std::vector<float> output_, output_bias_;

  std::vector<std::vector<float>*> parameter_vectors();
  std::vector<const std::vector<float>*> parameter_vectors() const;
};

std::vector<std::uint8_t> encode_bytes(const std::string& text);
std::string decode_bytes(const std::vector<std::uint8_t>& bytes);

}  // namespace tiny
