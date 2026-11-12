#pragma once

#include "Voice.h"
#include <array>
#include <cstdint>
#include <optional>

class SynthEngine {
  public:
      void prepareToPlay(double sampleRate, int samplesPerBlock);
      void note_on(int midi_note , float velocity);
      void note_off(int midi_note);
      [[nodiscard]] double process();

  private:
      double midi_to_hertz(const int midi_note) const;
      std::optional<int> find_voice();
      static constexpr int n_voices = 8;
      std::array<Voice,n_voices> voices{};
      std::array<int8_t,128> note_to_voice{};
      size_t n_voices_playing = 0;
      const float master_gain = (1.0 / std::sqrt(n_voices));
};
