#pragma once
#include "Envelope.h"
#include <cmath>
#include <numbers>

class Operator {
    public:
        void prepareToPlay(double sampleRate, int samplesPerBlock);
        void setFrequency(double _frequency);
        void setAmplitude(double _amplitude);
        void note_on();
        void note_off();
        bool is_playing() const;
        double process(double modulation);
    private:
        Envelope envelope;

        double sample_rate;
        double frequency = 440;
        double phase = 0.0;
        double amplitude = 1.0;
};
