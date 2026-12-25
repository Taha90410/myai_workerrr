# Tiny CUDA Transformer

A small, self-contained, decoder-only byte-level transformer written in C++17
with optional CUDA acceleration. It supports training on plain-text files,
checkpoint save/load, and autoregressive text generation. No external
dependencies are required.

> This is a compact educational model, not a pretrained assistant. It starts
> with random weights; train it on text before expecting meaningful output.
> The included trainer learns the output projection while keeping the
> transformer body fixed, so it is best suited to small experiments.

## Build

CPU build (works without CUDA):

```sh
cmake -S . -B build -DUSE_CUDA=OFF
cmake --build build -j
```

CUDA build (requires the NVIDIA CUDA Toolkit and a compatible GPU):

```sh
cmake -S . -B build -DUSE_CUDA=ON
cmake --build build -j
```

When CUDA is enabled, matrix multiplications run on the GPU. Use `--device
cpu` to force the CPU backend or `--device cuda` to require CUDA. A CUDA
backend is not silently replaced by CPU if initialization fails.

## Train

Train the output head on a UTF-8 text file:

```sh
./build/tiny_transformer train --text corpus.txt --checkpoint model.tt \
  --steps 2000 --context 64 --device cpu
```

Training starts from a randomly initialized model. To continue training a
checkpoint, pass `--load model.tt` as well. Training uses next-byte prediction
with Adam and prints the loss periodically.

## Generate

```sh
./build/tiny_transformer generate --checkpoint model.tt \
  --prompt "Once upon a time" --tokens 200 --temperature 0.8
```

Tokens are individual bytes (vocabulary size 256), so input is represented
losslessly without word-level tokenization. Generated output can contain
invalid UTF-8 byte sequences. The default model has two transformer blocks,
four attention heads, and a 64-wide hidden state. Checkpoints include the
model dimensions; the model is instantiated from those dimensions when
loading.

Run `tiny_transformer help` for all options.
