#pragma once

#include "juce_core/juce_core.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include "synth/Operator.h"
#include "synth/SynthEngine.h"
#include "synth/Voice.h"

//==============================================================================
class AudioPluginAudioProcessor final : public juce::AudioProcessor
{
public:
    //==============================================================================
    AudioPluginAudioProcessor();
    ~AudioPluginAudioProcessor() override;

    //==============================================================================
    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;

    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;

    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    using AudioProcessor::processBlock;

    //==============================================================================
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override;

    //==============================================================================
    const juce::String getName() const override;

    bool acceptsMidi() const override;
    bool producesMidi() const override;
    bool isMidiEffect() const override;
    double getTailLengthSeconds() const override;

    //==============================================================================
    int getNumPrograms() override;
    int getCurrentProgram() override;
    void setCurrentProgram (int index) override;
    const juce::String getProgramName (int index) override;
    void changeProgramName (int index, const juce::String& newName) override;

    //==============================================================================
    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

private:
    //==============================================================================
    juce::AudioProcessorValueTreeState parameters;

    std::atomic<float> *templateParameter;

    juce::NormalisableRange<float> templateRange = {0.01f, 1.6f, 0.01f};

    float startingValues[1] = {0.5};


    juce::NormalisableRange<float> normalisableRanges[1] = {templateRange};
    std::string parameterNames[1] = {"template"};
    juce::ParameterID templateParam {"uTemplate", 1};
    juce::ParameterID parameterIDs[1] = {templateParam};

    SynthEngine fm_synth;    

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AudioPluginAudioProcessor)
};
