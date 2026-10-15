cmake_minimum_required(VERSION 3.18)
project(FMSynth VERSION 0.0.1)

add_subdirectory(modules)

juce_add_plugin(FMSynth
        COMPANY_NAME Application
        PLUGIN_MANUFACTURER_CODE Nord
        PLUGIN_CODE FMs3
        FORMATS Standalone VST3
        PRODUCT_NAME "FMSynth"
        IS_SYNTH TRUE
)

juce_generate_juce_header(FMSynth)

#file(GLOB HANDLER_FILES "handlers/*.cpp")
#file(GLOB GUI_FILES "gui/*.cpp")
#file(GLOB ARRANGER_FILES "arranger/*.cpp")
#file(GLOB SERVICE_FILES "service/*.cpp")

set(ALL_SOURCE_FILES
    PluginEditor.cpp
    PluginProcessor.cpp
    #${HANDLER_FILES}
    #${GUI_FILES}
    #${ARRANGER_FILES}
    #${SERVICE_FILES}
)

target_sources(FMSynth
        PRIVATE
        ${ALL_SOURCE_FILES}
)

target_compile_definitions(FMSynth
        PUBLIC
        JUCE_REPORT_APP_USAGE=0
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        JUCE_USE_CUSTOM_PLUGIN_STANDALONE_APP=0
        JUCE_USE_FLAC=1          
        JUCE_USE_OGGVORBIS=1     
        JUCE_USE_MP3AUDIOFORMAT=1 
        JUCE_ALSA=1
        JUCE_JACK=0
        JUCE_USE_OSS=0
        JUCE_USE_PULSEAUDIO=0
)

target_link_libraries(FMSynth
        PRIVATE
        juce::juce_audio_utils
        juce::juce_dsp
        juce::juce_audio_formats
        juce::juce_gui_basics
        PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

target_compile_features(FMSynth PRIVATE cxx_std_20)
