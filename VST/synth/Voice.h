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
        void set_ratio(size_t op_index, int ratio);
        void set_adsr(size_t op_index, double attack_time, double decay_time, double sustain, double release_time);
        float process();
    private:
        std::array<Operator, 6> operators{};
        Router router;
};
