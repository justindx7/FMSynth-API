# FMSync: DX7 PatchGenerator 

This tool generates patches compatible with the Yamaha DX7 FM Synth (and therefore also Dexed) from audio input samples.

This code is part of our submission for the final project of the Audio Processing and Indexing course. This course is part of the Master Computer Science at Leiden University. Example audio input can be found in [audio/input directory of the repository](audio/input). You can listen to generated patches on our [website](https://justindx7.github.io/FMSynth-API/).

## Usage
```shell
git clone https://github.com/justindx7/FMSynth-API
cd new_approach
uv sync
```
### Training the model
```shell
uv run train.py 
```
### Running inference 
```shell
uv run inference.py <path/to/c3_or_a2_sample.wav> <path/to/model.pt> <path/to/outfile.sysex>
```
