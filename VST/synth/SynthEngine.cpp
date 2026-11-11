#include "SynthEngine.h"
#include <cmath>

void SynthEngine::prepareToPlay(double sampleRate, int samplesPerBlock) {
    for (auto &voice : voices) {
        voice.prepareToPlay(sampleRate, samplesPerBlock);
    }
    note_to_voice.fill(-1);
}

void SynthEngine::note_on(int midi_note , float velocity) {
    if(n_voices_playing < n_voices) {
        for(size_t voice_index = 0; voice_index < n_voices; voice_index++) {
            if(!is_playing[voice_index]){
                is_playing[voice_index] = true;
                note_to_voice[midi_note] = voice_index;
                voices[voice_index].note_on(midi_to_hertz(midi_note),velocity);
                n_voices_playing++;
                break;
            }
        }
    }
}

void SynthEngine::note_off(int midi_note) {
    if(note_to_voice[midi_note] != -1) {
        n_voices_playing--;
        uint8_t voice_index = note_to_voice[midi_note];
        voices[voice_index].note_off();
        is_playing[voice_index] = false;
        note_to_voice[midi_note] = -1;
    }
}

double SynthEngine::midi_to_hertz(int midi_note) {
    return 440.0 * std::pow(2.0, (midi_note - 69) / 12.0);
}

double SynthEngine::process() {
    double output = 0;
    for(auto& voice : voices) {
        output += voice.process();
    }
    return output * master_gain;
}
