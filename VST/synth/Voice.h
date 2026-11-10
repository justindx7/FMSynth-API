#pragma once

#include "Operator.h"
#include "Router.h"
#include <array>

class Voice {
    public:
        void prepareToPlay(double sampleRate, int samplesPerBlock);
        float process();
    private:
        bool isPlaying = false;
        std::array<Operator, 6> operators{};
        Router router;
};
