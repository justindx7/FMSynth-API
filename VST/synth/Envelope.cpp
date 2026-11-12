#include "Envelope.h"
#include <iostream>
#include <ostream>

void Envelope::prepareToPlay(double sampleRate, int samplesPerBlock) {
    sample_rate = sampleRate;
    set_adsr(0.5, 0.4, 0.7, 0.5);
}

void Envelope::note_on() {
    state = Envelope::States::ATTACK;
}

void Envelope::note_off() {
    state = Envelope::States::RELEASE;
    release_incr = (output / (sample_rate * release_time));
}

void Envelope::set_adsr(double attack_time, double  decay_time, double _sustain, double _release_time) {
    attack_incr = (1.0 / (sample_rate * attack_time));
    decay_incr  = ((1.0 - _sustain) / (sample_rate * decay_time));
    sustain = _sustain;
    release_time = _release_time;
}

bool Envelope::is_playing() const {
   return state != States::IDLE; 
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
