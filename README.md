# DX7 Patch Generator using ConvNext

This tool generates patches compatible with the Yamaha DX7 FM Synth (and therefore also Dexed) from audio input samples.

This code is part of our submission for the final project of the Audio Processing and Indexing course. This course is part of the Master Computer Science at Leiden University.

## Installation

### ConvNext

See the [installation instructions](ConvNext/README.md) in the `ConvNext` folder.

### VST

#### Dependencies

```shell
sudo apt update
sudo apt install libasound2-dev libjack-jackd2-dev \
    ladspa-sdk \
    libcurl4-openssl-dev  \
    libfreetype-dev libfontconfig1-dev \
    libx11-dev libxcomposite-dev libxcursor-dev libxext-dev libxinerama-dev libxrandr-dev libxrender-dev libxi-dev \
    libwebkit2gtk-4.1-dev \
    libegl-dev \
    libglu1-mesa-dev mesa-common-dev
```

#### Building the VST

```shell
cd VST/
mkdir build
cd build
cmake ..
make
```