# DX7 Patch Creator ConvNext Model

## Installation

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) to be installed beforehand.

```shell
uv sync
```

## Usage

### Training the model

```shell
uv run patch_extractor.py #extract patches for model training
uv run train.py #create and train the model
```

### Model Inference and patch generation

The tool works best on audio samples of (repeated and) held C3 or A2 notes. For reference, you can listen to our own [collection of curated audio samples](AudioSamples/Curated/).

```shell
uv run inference.py path/to/audio_sample.wav
```

The project uses torchcodec to decode audio samples, so it should support samples in most common audio file formats.
