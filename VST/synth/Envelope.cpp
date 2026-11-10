#include "Envelope.h"

void Envelope::prepareToPlay(double sampleRate, int samplesPerBlock) {
    sample_rate = sampleRate;
}

void Envelope::note_on() {
    state = Envelope::States::ATTACK;
}

void Envelope::note_off() {
    state = Envelope::States::RELEASE;
}

void Envelope::set_adsr(double attack_time, double  decay_time, double _sustain, double release_time) {
    attack_incr = (1.f / (sample_rate * attack_time));
    attack_incr = (1.f / (sample_rate * decay_time));
    sustain = _sustain;
    attack_incr = (1.f / (sample_rate * release_time));
}

float Envelope::process() {
    switch (state) {
    case States::IDLE:
        return 0.0f;

    case States::ATTACK:
        output += attack_incr;
        if (output >= 1.f) {
            output = 1.f;
            state = Envelope::States::DECAY;
        }
        break;

    case States::DECAY:
        output -= decay_incr;
        if (output <= sustain) {
            output = sustain;
            state = Envelope::States::SUSTAIN;
        }
        break;

    case States::SUSTAIN:
        output = sustain;
        break;

    case States::RELEASE:
        output -= release_incr;
        if (output <= 0.f) {
            output = 0.f;
            state = Envelope::States::IDLE;
        }
        break;
    }
    return output;
}
