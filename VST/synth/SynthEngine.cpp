#include "SynthEngine.h"
#include <cmath>
#include <optional>

void SynthEngine::prepareToPlay(double sampleRate, int samplesPerBlock) {
    for (auto &voice : voices) {
        voice.prepareToPlay(sampleRate, samplesPerBlock);
    }
    note_to_voice.fill(-1);
}

// TODO maybe implement voice stealing
std::optional<int> SynthEngine::find_voice() {
    for(size_t voice_index = 0; voice_index < n_voices; voice_index++) {
        if(!voices[voice_index].is_active()) {
            return voice_index;
        }
    }
    return std::nullopt;
}

void SynthEngine::note_on(int midi_note, float velocity) {
    if (n_voices_playing < n_voices) {
        std::optional<int> voice_index = find_voice();
        if(voice_index.has_value()){
            note_to_voice[midi_note] = voice_index.value();
            voices[voice_index.value()].note_on(midi_to_hertz(midi_note), velocity);
            n_voices_playing++;
        }
    }
}

void SynthEngine::note_off(int midi_note) {
    if(note_to_voice[midi_note] != -1) {
        n_voices_playing--;
        uint8_t voice_index = note_to_voice[midi_note];
        voices[voice_index].note_off();
        note_to_voice[midi_note] = -1;
    }
}

double SynthEngine::midi_to_hertz(const int midi_note) const {
    return 440.0 * std::pow(2.0, (midi_note - 69) / 12.0);
}

double SynthEngine::process() {
    double output = 0;
    int n_voices_active = 0;
    for(auto& voice : voices) {
        output += voice.process();
        if(voice.is_active()) {
            n_voices_active++;
        }
    }
    if(n_voices_active > 0) {
        //output = output/n_voices_active;
    }
    return output * master_gain * 0.8;
}
