#include "Voice.h"
#include <iostream>


void Voice::prepareToPlay(double sampleRate, int samplesPerBlock) {
    for(Operator& op : operators) {
        op.prepareToPlay(sampleRate, samplesPerBlock);
    }
}
void Voice::note_on(double frequency, double velocity) {
    for(auto& op : operators){
        op.setFrequency(frequency);
        op.setAmplitude(velocity);
        op.note_on();
    }
}

void Voice::note_off() {
    for(auto& op : operators){
        op.note_off();
    }
}

bool Voice::is_active() const{
    for(const auto& op : operators){
        if(op.is_playing()){
            return true;
        }
    }
    return false;
}

void Voice::set_adsr(size_t op_index, double attack_time, double decay_time, double sustain, double release_time) {
    operators[op_index];
}

float Voice::process() {
    std::array<float, 6> modulations{};
    float output = 0;

    for (size_t i = operators.size(); i --> 0;) {
        // calculate all the sample outputs at once
        float out = operators[i].process(modulations[i]);

        for (size_t k = 0; k < router.algo6.num_connections; k++) {
            const auto &connection = router.algo6.routing[k];
            if(connection.source == i){
                modulations[connection.destination] += out;
            }
        }
        if (router.algo6.is_carrier[i]) {
            output += out;
        }
    }
    return output;
}
