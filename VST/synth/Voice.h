#pragma once

#include "Operator.h"
#include "Router.h"
#include <array>

class Voice {
    public:
        void prepareToPlay(double sampleRate, int samplesPerBlock);
        void note_on(double frequency, double velocity);
        void note_off();
        bool is_active() const;
        float process();
    private:
        std::array<Operator, 6> operators{};
        Router router;
};
