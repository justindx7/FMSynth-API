#pragma once

class Envelope {
  public:
    void prepareToPlay(double sampleRate, int samplesPerBlock);
    void note_on();
    void note_off();
    void set_adsr(double attack_time, double  decay_time, double _sustain, double release_time);
    bool is_playing() const;
    float process();

  private:
    enum class States {
        IDLE,
        ATTACK,
        DECAY,
        SUSTAIN,
        RELEASE,
    };

    States state{Envelope::States::IDLE};
    double sample_rate;
    double output = 0.0f;

    double attack_incr = 0.0f;
    double decay_incr = 0.0f;
    double sustain = 0.0f;
    double release_incr = 0.0f;
    double release_time = 0.0f;

};
