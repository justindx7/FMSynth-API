


Dependencies:
```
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

How to build VST:
```
cd VST/
mkdir build
cd build
cmake ..
make
```
