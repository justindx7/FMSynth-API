#include "Operator.h"
#include <iostream>

void Operator::prepareToPlay(double sampleRate, int samplesPerBlock) {
    sample_rate = sampleRate;
    envelope.prepareToPlay(sampleRate, samplesPerBlock);
}

void Operator::setFrequency(double _frequency) {
    frequency = _frequency;
}

void Operator::setAmplitude(double _amplitude) {
    amplitude = _amplitude;
}
void Operator::note_on() {
    envelope.note_on();
}

void Operator::note_off() {
    envelope.note_off();
}

bool Operator::is_playing() const{
    return envelope.is_playing();
}

double Operator::process(double modulation) {
    double output = (amplitude * envelope.process()) * std::sin(2 * std::numbers::pi * phase + modulation);
    phase += frequency / sample_rate; 
    phase -= std::floor(phase);
    return output;
}
