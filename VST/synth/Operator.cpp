#include "Operator.h"
#include <iostream>

void Operator::prepareToPlay(double sampleRate, int samplesPerBlock) {
    sample_rate = sampleRate;
}

void Operator::setFrequency(double _frequency) {
    frequency = _frequency;
}

void Operator::setAmplitude(double _amplitude) {
    amplitude = _amplitude;
}

double Operator::process(double modulation) {
    double output = amplitude * std::sin(2 * std::numbers::pi * phase + modulation);
    phase += frequency / sample_rate; 
    phase -= std::floor(phase);
    return output;
}
