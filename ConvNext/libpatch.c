#include "stdio.h"
#include "stdint.h"
#include "stdlib.h"

/*
 * Functions to take a list of 145 DX7 parameters and write them as a DX7 SYSEX file
 * tensor_to_bulk_patches is intended to be called from python
 *
 * Contains a looooot of magic numbers because of how files like this work
 *
 * Written by [TODO credits n such]
 *
 * DX7 SYSEX FORMAT
 * https://homepages.abdn.ac.uk/d.j.benson/pages/dx7/sysex-format.txt
 *
 */

typedef uint8_t u8;

typedef struct __attribute__((packed)) {
    u8 header[6];
    u8 patches[128*32];
    u8 checksum;
    u8 tail;
} _Sysex_t;

// Pack 21 oscilator parameters into 17 bytes
void _pack_oscillator(u8 oscillator[21], u8 bin[17]) {
    bin[ 0] = oscillator[ 0]; // EG rate 1 - 4
    bin[ 1] = oscillator[ 1];
    bin[ 2] = oscillator[ 2];
    bin[ 3] = oscillator[ 3];
    bin[ 4] = oscillator[ 4]; // EG level 1 - 4
    bin[ 5] = oscillator[ 5];
    bin[ 6] = oscillator[ 6];
    bin[ 7] = oscillator[ 7];
    bin[ 8] = oscillator[ 8]; // Breakpoint
    bin[ 9] = oscillator[ 9]; // Left depth
    bin[10] = oscillator[10]; // Right depth

    bin[11] = ((oscillator[12] & 0b11) << 2) | (oscillator[11] & 0b11); // Left curve & right curve
    bin[12] = ((0b1111 & oscillator[20]) << 3) | (0b111 & oscillator[13]); // Detune & Rate scaling
    bin[13] = ((0x7 & oscillator[15]) << 2) | (0x3 & oscillator[14]); // Key velocity & amp mod sens
    bin[14] = oscillator[16]; // Output level
    bin[15] = ((0x1f & oscillator[18]) << 1) | (0x1 & oscillator[17]); // Frequency coarse & oscillator mode
    bin[16] = oscillator[19]; // Frequency fine
}

// Pack 145 parameters and 10 characters into 128 bytes
void _pack_patch(u8 patch[145], char name[11], u8 bin[128]) {

    // 6 oscillators of 21 values into 17 bytes
    for (size_t i = 0; i < 6; i++) {
        _pack_oscillator(&patch[i*21], &bin[i*17]);
    }

    bin[102] = patch[126]; // Pitch EG Rate 1-4
    bin[103] = patch[127];
    bin[104] = patch[128];
    bin[105] = patch[129];
    bin[106] = patch[130]; // Pitch EG Level 1-4
    bin[107] = patch[131];
    bin[108] = patch[132];
    bin[109] = patch[133];
    bin[110] = 0b11111 & patch[134]; // Algorithm
    bin[111] = ((0b1 & patch[136]) << 3) | (0b111 & patch[135]); // Oscillator sync & feedback
    bin[112] = patch[137]; // LFO Speed
    bin[113] = patch[138]; // LFO Delay
    bin[114] = patch[139]; // LFO pitch mod depth
    bin[115] = patch[140]; // LFO amp mod depth
    bin[116] = ((0b111 & patch[143]) << 4) | ((0b111 & patch[142]) << 1) | (0b1 & patch[141]); // pitch mod & waveform & LFO sync
    bin[117] = patch[144]; // Transpose

    for (size_t i = 0; i < 10; i++) {
        bin[118 + i] = name[i];
    }
}

// Convert an array of 145 1-byte parameters and a 10 character name into
// a packed sysex file, filling it with 32 copies of the same patch
// write the output to the file filename
void tensor_to_bulk_patches(uint8_t values[145], char patchname[11], char* filename) {

    FILE* outfile;
    _Sysex_t output;

    if (!(outfile = fopen(filename, "wb"))) {
        fprintf(stderr, "Cannot write to output file\n");
        return;
    }

    // Magic numbers for the file header
    output.header[0] = 0xf0;
    output.header[1] = 0x43;
    output.header[2] = 0x00;
    output.header[3] = 0x09;
    output.header[4] = 0x20;
    output.header[5] = 0x00;

    // Fill the output
    for (size_t i = 0; i < 32; i++) {
        _pack_patch(values, patchname, &output.patches[i*128]);
    }

    // Create the checksum
    // Had some problems with this so ended up taking the loop from Dexed
    // so at least it'll be guaranteed correct there
    output.checksum = 0;
    for (size_t i = 0; i < 4096; i++) {
        output.checksum -= output.patches[i];
    }
    output.checksum &= 0b01111111;

    output.tail = 0xf7; // Magic value

    fwrite(&output, sizeof(_Sysex_t), 1, outfile);
    fclose(outfile);
}


// vvv For testing, doesn't get run as part of the library
// int main() {
//     u8 patch[145] = {99, 38, 46,  0, 99, 72, 72,  0, 39, 24,  0,  3,  3,  3,
//              0,  0, 53,  0,  1,  0, 14, 99, 39, 75, 71, 99, 71, 64,
//              0, 39,  0,  0,  3,  3,  2,  0,  2, 81,  0,  1,  0, 14,
//             99, 76, 87, 99, 99, 88, 78,  0, 39, 36,  0,  3,  3,  1,
//              0,  0, 99,  0,  1,  0, 14, 99, 39, 25, 91, 99, 71, 13,
//              0, 39, 39,  0,  3,  3,  0,  0,  0, 85,  0,  1,  0,  7,
//             61, 38, 25, 98, 99, 72, 10,  0,  3, 99,  0,  3,  3,  0,
//              0,  1, 77,  0,  1,  0,  7, 99, 76, 99, 91, 99, 88, 96,
//              0, 39,  0,  0,  0,  3,  0,  0,  0, 99,  0,  2,  0,  7,
//              0,  0,  1,  0, 50, 50, 50, 50, 14,  7,  1, 37,  0,  0,
//              0,  0,  0,  4, 12};

//     tensor_to_bulk_patches(patch, "pumbasoes ", "sysout.sysex");
// }