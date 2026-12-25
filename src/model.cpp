#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace tiny {

#ifdef TINY_TRANSFORMER_CUDA
void initialize_cuda();
void cuda_matmul(const float* a, const float* b, float* out, int rows,
                 int inner, int columns);
#endif

bool cuda_compiled() {
#ifdef TINY_TRANSFORMER_CUDA
  return true;
#else
  return false;
#endif
}

void initialize_device(Device device) {
  if (device == Device::CPU) return;
#ifdef TINY_TRANSFORMER_CUDA
  initialize_cuda();
#else
  throw std::runtime_error(
      "CUDA was not enabled at build time; rebuild with -DUSE_CUDA=ON");
#endif
}

void matmul(const float* a, const float* b, float* out, int rows, int inner,
            int columns, Device device) {
  if (device == Device::CUDA) {
#ifdef TINY_TRANSFORMER_CUDA
    cuda_matmul(a, b, out, rows, inner, columns);
    return;
#else
    throw std::runtime_error("CUDA backend is not available in this build");
#endif
  }
  std::fill(out, out + static_cast<std::size_t>(rows) * columns, 0.0f);
  for (int i = 0; i < rows; ++i) {
    for (int k = 0; k < inner; ++k) {
      const float value = a[static_cast<std::size_t>(i) * inner + k];
      for (int j = 0; j < columns; ++j) {
        out[static_cast<std::size_t>(i) * columns + j] +=
            value * b[static_cast<std::size_t>(k) * columns + j];
      }
    }
  }
}

namespace {

void initialize_matrix(std::vector<float>& values, int rows, int columns,
                       std::mt19937& rng) {
  const float scale = std::sqrt(2.0f / static_cast<float>(rows + columns));
  std::normal_distribution<float> distribution(0.0f, scale);
  values.resize(static_cast<std::size_t>(rows) * columns);
  for (float& value : values) value = distribution(rng);
}

void normalize(std::vector<float>& values, int rows, int width,
               const std::vector<float>& scale,
               const std::vector<float>& bias) {
  constexpr float epsilon = 1e-5f;
  for (int row = 0; row < rows; ++row) {
    float mean = 0.0f;
    for (int col = 0; col < width; ++col)
      mean += values[static_cast<std::size_t>(row) * width + col];
    mean /= width;
    float variance = 0.0f;
    for (int col = 0; col < width; ++col) {
      const float diff =
          values[static_cast<std::size_t>(row) * width + col] - mean;
      variance += diff * diff;
    }
    variance /= width;
    const float inverse_stddev = 1.0f / std::sqrt(variance + epsilon);
    for (int col = 0; col < width; ++col) {
      const std::size_t index = static_cast<std::size_t>(row) * width + col;
      values[index] =
          (values[index] - mean) * inverse_stddev * scale[col] + bias[col];
    }
  }
}

void residual_add(std::vector<float>& destination,
                  const std::vector<float>& source) {
  for (std::size_t i = 0; i < destination.size(); ++i)
    destination[i] += source[i];
}

void linear(const std::vector<float>& input, std::vector<float>& output,
            int rows, int input_width, int output_width,
            const std::vector<float>& weights, Device device) {
  output.resize(static_cast<std::size_t>(rows) * output_width);
  matmul(input.data(), weights.data(), output.data(), rows, input_width,
         output_width, device);
}

}  // namespace

Transformer::Transformer(ModelConfig config) : config_(config) {
  if (config_.vocabulary != 256 || config_.width < 4 || config_.width > 512 ||
      config_.heads < 1 ||
      config_.width % config_.heads != 0 || config_.layers < 1 ||
      config_.layers > 8 || config_.context < 1 || config_.context > 8192) {
    throw std::invalid_argument("invalid model dimensions");
  }

  std::mt19937 rng(0x5EED1234u);
  initialize_matrix(embeddings_, config_.vocabulary, config_.width, rng);
  initialize_matrix(positions_, config_.context, config_.width, rng);
  final_scale_.assign(config_.width, 1.0f);
  final_bias_.assign(config_.width, 0.0f);
  blocks_.resize(config_.layers);
  for (Block& block : blocks_) {
    initialize_matrix(block.query, config_.width, config_.width, rng);
    initialize_matrix(block.key, config_.width, config_.width, rng);
    initialize_matrix(block.value, config_.width, config_.width, rng);
    initialize_matrix(block.attention_out, config_.width, config_.width, rng);
    initialize_matrix(block.feed_forward_in, config_.width,
                      config_.width * 4, rng);
    initialize_matrix(block.feed_forward_out, config_.width * 4,
                      config_.width, rng);
    block.norm1_scale.assign(config_.width, 1.0f);
    block.norm1_bias.assign(config_.width, 0.0f);
    block.norm2_scale.assign(config_.width, 1.0f);
    block.norm2_bias.assign(config_.width, 0.0f);
  }
  initialize_matrix(output_, config_.width, config_.vocabulary, rng);
  output_bias_.assign(config_.vocabulary, 0.0f);
}

std::vector<float> Transformer::hidden(
    const std::vector<std::uint8_t>& tokens, Device device) const {
  if (tokens.empty()) throw std::invalid_argument("prompt must not be empty");
  const int width = config_.width;
  const int length = static_cast<int>(
      std::min<std::size_t>(tokens.size(), static_cast<std::size_t>(config_.context)));
  const std::size_t start = tokens.size() - static_cast<std::size_t>(length);
  std::vector<float> state(static_cast<std::size_t>(length) * width);

  for (int row = 0; row < length; ++row) {
    const std::size_t embedding_offset =
        static_cast<std::size_t>(tokens[start + row]) * width;
    const std::size_t position_offset = static_cast<std::size_t>(row) * width;
    for (int col = 0; col < width; ++col)
      state[position_offset + col] =
          embeddings_[embedding_offset + col] +
          positions_[position_offset + col];
  }

  const int head_width = width / config_.heads;
  for (const Block& block : blocks_) {
    std::vector<float> query, key, value;
    linear(state, query, length, width, width, block.query, device);
    linear(state, key, length, width, width, block.key, device);
    linear(state, value, length, width, width, block.value, device);

    std::vector<float> attention(static_cast<std::size_t>(length) * width, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    std::vector<float> scores(static_cast<std::size_t>(length));
    for (int head = 0; head < config_.heads; ++head) {
      const int offset = head * head_width;
      for (int row = 0; row < length; ++row) {
        float max_score = -std::numeric_limits<float>::infinity();
        for (int key_row = 0; key_row <= row; ++key_row) {
          float score = 0.0f;
          for (int col = 0; col < head_width; ++col) {
            score += query[static_cast<std::size_t>(row) * width + offset + col] *
                     key[static_cast<std::size_t>(key_row) * width + offset + col];
          }
          scores[key_row] = score * scale;
          max_score = std::max(max_score, scores[key_row]);
        }
        float denominator = 0.0f;
        for (int key_row = 0; key_row <= row; ++key_row) {
          scores[key_row] = std::exp(scores[key_row] - max_score);
          denominator += scores[key_row];
        }
        for (int key_row = 0; key_row <= row; ++key_row) {
          const float probability = scores[key_row] / denominator;
          for (int col = 0; col < head_width; ++col) {
            attention[static_cast<std::size_t>(row) * width + offset + col] +=
                probability *
                value[static_cast<std::size_t>(key_row) * width + offset + col];
          }
        }
      }
    }

    std::vector<float> projected;
    linear(attention, projected, length, width, width, block.attention_out,
           device);
    residual_add(projected, state);
    normalize(projected, length, width, block.norm1_scale, block.norm1_bias);

    std::vector<float> feed_forward;
    linear(projected, feed_forward, length, width, width * 4,
           block.feed_forward_in, device);
    for (float& value : feed_forward) value = std::max(value, 0.0f);
    std::vector<float> feed_forward_out;
    linear(feed_forward, feed_forward_out, length, width * 4, width,
           block.feed_forward_out, device);
    residual_add(feed_forward_out, projected);
    normalize(feed_forward_out, length, width, block.norm2_scale,
              block.norm2_bias);
    state.swap(feed_forward_out);
  }

  normalize(state, length, width, final_scale_, final_bias_);
  state.resize(static_cast<std::size_t>(width));
  return state;
}

std::vector<float> Transformer::logits(
    const std::vector<std::uint8_t>& tokens, Device device) const {
  const std::vector<float> features = hidden(tokens, device);
  std::vector<float> result(config_.vocabulary);
  matmul(features.data(), output_.data(), result.data(), 1, config_.width,
         config_.vocabulary, device);
  for (int i = 0; i < config_.vocabulary; ++i)
    result[i] += output_bias_[i];
  return result;
}

void Transformer::train_output(const std::vector<std::uint8_t>& text, int steps,
                               float learning_rate, Device device) {
  if (text.size() < 2) throw std::invalid_argument("training text needs 2+ bytes");
  if (steps < 1 || learning_rate <= 0.0f)
    throw std::invalid_argument("steps and learning rate must be positive");

  std::vector<float> first_m(output_.size(), 0.0f), second_m(output_.size(), 0.0f);
  std::vector<float> first_v(output_.size(), 0.0f), second_v(output_.size(), 0.0f);
  std::vector<float> bias_m(output_bias_.size(), 0.0f);
  std::vector<float> bias_v(output_bias_.size(), 0.0f);
  constexpr float beta1 = 0.9f;
  constexpr float beta2 = 0.999f;
  constexpr float epsilon = 1e-8f;
  double loss_sum = 0.0;
  int loss_steps = 0;

  for (int step = 1; step <= steps; ++step) {
    const std::size_t position =
        static_cast<std::size_t>(step - 1) % (text.size() - 1);
    const std::size_t begin =
        position + 1 > static_cast<std::size_t>(config_.context)
            ? position + 1 - static_cast<std::size_t>(config_.context)
            : 0;
    const std::vector<std::uint8_t> context(
        text.begin() + static_cast<std::ptrdiff_t>(begin),
        text.begin() + static_cast<std::ptrdiff_t>(position + 1));
    const std::vector<float> features = hidden(context, device);
    std::vector<float> scores(config_.vocabulary);
    matmul(features.data(), output_.data(), scores.data(), 1, config_.width,
           config_.vocabulary, device);
    const int target = text[position + 1];
    float maximum = -std::numeric_limits<float>::infinity();
    for (int token = 0; token < config_.vocabulary; ++token) {
      scores[token] += output_bias_[token];
      maximum = std::max(maximum, scores[token]);
    }
    float total = 0.0f;
    for (float& score : scores) {
      score = std::exp(score - maximum);
      total += score;
    }
    loss_sum += std::log(total) + maximum -
                (maximum + std::log(std::max(scores[target], epsilon)));
    ++loss_steps;
    for (float& score : scores) score /= total;
    scores[target] -= 1.0f;

    const float correction1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    const float correction2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    for (int col = 0; col < config_.width; ++col) {
      for (int token = 0; token < config_.vocabulary; ++token) {
        const std::size_t index =
            static_cast<std::size_t>(col) * config_.vocabulary + token;
        const float gradient = features[col] * scores[token];
        first_m[index] = beta1 * first_m[index] + (1.0f - beta1) * gradient;
        second_m[index] =
            beta2 * second_m[index] + (1.0f - beta2) * gradient * gradient;
        const float m_hat = first_m[index] / correction1;
        const float v_hat = second_m[index] / correction2;
        output_[index] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
      }
    }
    for (int token = 0; token < config_.vocabulary; ++token) {
      const float gradient = scores[token];
      bias_m[token] = beta1 * bias_m[token] + (1.0f - beta1) * gradient;
      bias_v[token] = beta2 * bias_v[token] + (1.0f - beta2) * gradient * gradient;
      const float m_hat = bias_m[token] / correction1;
      const float v_hat = bias_v[token] / correction2;
      output_bias_[token] -=
          learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
    }
    if (step % 100 == 0 || step == steps) {
      std::cout << "step " << step << "/" << steps << " loss "
                << (loss_sum / loss_steps) << '\n';
      loss_sum = 0.0;
      loss_steps = 0;
    }
  }
}

std::vector<std::vector<float>*> Transformer::parameter_vectors() {
  std::vector<std::vector<float>*> result = {
      &embeddings_, &positions_, &final_scale_, &final_bias_};
  for (Block& block : blocks_) {
    result.insert(result.end(),
                  {&block.query, &block.key, &block.value, &block.attention_out,
                   &block.feed_forward_in, &block.feed_forward_out,
                   &block.norm1_scale, &block.norm1_bias, &block.norm2_scale,
                   &block.norm2_bias});
  }
  result.insert(result.end(), {&output_, &output_bias_});
  return result;
}

std::vector<const std::vector<float>*> Transformer::parameter_vectors() const {
  std::vector<const std::vector<float>*> result = {
      &embeddings_, &positions_, &final_scale_, &final_bias_};
  for (const Block& block : blocks_) {
    result.insert(result.end(),
                  {&block.query, &block.key, &block.value, &block.attention_out,
                   &block.feed_forward_in, &block.feed_forward_out,
                   &block.norm1_scale, &block.norm1_bias, &block.norm2_scale,
                   &block.norm2_bias});
  }
  result.insert(result.end(), {&output_, &output_bias_});
  return result;
}

void Transformer::save(const std::string& path) const {
  std::ofstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open checkpoint for writing: " + path);
  const char magic[8] = {'T', 'T', 'M', 'O', 'D', 'E', 'L', '1'};
  file.write(magic, sizeof(magic));
  const std::int32_t dimensions[] = {config_.vocabulary, config_.width,
                                     config_.heads, config_.layers,
                                     config_.context};
  file.write(reinterpret_cast<const char*>(dimensions), sizeof(dimensions));
  for (const auto* values : parameter_vectors()) {
    const std::uint64_t count = values->size();
    file.write(reinterpret_cast<const char*>(&count), sizeof(count));
    file.write(reinterpret_cast<const char*>(values->data()),
                static_cast<std::streamsize>(values->size() * sizeof(float)));
  }
  if (!file) throw std::runtime_error("failed while writing checkpoint: " + path);
}

Transformer Transformer::load(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open checkpoint: " + path);
  char magic[8]{};
  file.read(magic, sizeof(magic));
  if (std::memcmp(magic, "TTMODEL1", 8) != 0)
    throw std::runtime_error("invalid checkpoint header");
  std::int32_t dimensions[5]{};
  file.read(reinterpret_cast<char*>(dimensions), sizeof(dimensions));
  if (!file) throw std::runtime_error("truncated checkpoint dimensions");
  Transformer model(ModelConfig{dimensions[0], dimensions[1], dimensions[2],
                                dimensions[3], dimensions[4]});
  for (std::vector<float>* values : model.parameter_vectors()) {
    std::uint64_t count = 0;
    file.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!file || count != values->size())
      throw std::runtime_error("checkpoint parameter size mismatch");
    file.read(reinterpret_cast<char*>(values->data()),
              static_cast<std::streamsize>(values->size() * sizeof(float)));
    if (!file) throw std::runtime_error("truncated checkpoint parameters");
  }
  return model;
}

std::vector<std::uint8_t> encode_bytes(const std::string& text) {
  std::vector<std::uint8_t> result;
  result.reserve(text.size());
  for (unsigned char byte : text) result.push_back(byte);
  return result;
}

std::string decode_bytes(const std::vector<std::uint8_t>& bytes) {
  return std::string(bytes.begin(), bytes.end());
}

}  // namespace tiny
