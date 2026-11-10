#pragma once
#include "Envelope.h"
#include <cmath>
#include <numbers>

class Operator {
    public:
        void prepareToPlay(double sampleRate, int samplesPerBlock);
        double process(double modulation);
        void setFrequency(double _frequency);
        void setAmplitude(double _amplitude);
    private:
        Envelope envelope;

        double sample_rate;
        double frequency = 440;
        double phase = 0.0;
        double amplitude = 1.0;
};
