#include "stdio.h"
#include "stdint.h"
#include "stdlib.h"

/*
DX7 SYSEX FORMAT
https://homepages.abdn.ac.uk/d.j.benson/pages/dx7/sysex-format.txt
*/

typedef uint8_t u8;

// Pack 21 oscilator parameters into 17 bytes
void pack_oscillator(u8 oscillator[21], u8 bin[17]) {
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

    bin[11] = (0b11 & oscillator[11]) << 2; // Left curve
    bin[11] += 0b11 & oscillator[12];       // Right curve

    bin[12] = (0b1111 & oscillator[20]) << 3; // Detune
    bin[12] += 0b111 & oscillator[13];        // Rate scaling

    bin[13] = (0b111 * oscillator[15]) << 2; // Key velocity
    bin[13] += 0b11 & oscillator[14];        // Amp mod sens

    bin[14] = oscillator[16]; // Output level

    bin[15] = (0b11111 & oscillator[18]) << 1; // Frequency coarse
    bin[15] = 0b1 & oscillator[17]; // Oscillator mode

    bin[16] = oscillator[19]; // Frequency fine
}

// Pack 145 parameters and 10 characters into 128 bytes
void pack_patch(u8 patch[145], char name[11], u8 bin[128]) {
    for (size_t i = 0; i < 6; i++) {
        // 6 oscillators of 21 values into 17 bytes
        pack_oscillator(&patch[i*21], &bin[i*17]);
    }
    bin[102] = patch[126]; // Pitch EG Rate 1-4
    bin[103] = patch[127];
    bin[104] = patch[128];
    bin[105] = patch[129];
    bin[106] = patch[130]; // Pitch EG Level 1-4
    bin[107] = patch[131];
    bin[108] = patch[132];
    bin[109] = patch[133];
    bin[110] = 0b11111 & patch[135]; // Algorithm
    bin[111] = (0b1 & patch[136]) << 3; // Oscillator sync
    bin[111] += 0b111 & patch[135]; // Feedback
    bin[112] = patch[137]; // LFO Speed
    bin[113] = patch[138]; // LFO Delay
    bin[114] = patch[139]; // LFO pitch mod depth
    bin[115] = patch[140]; // LFO amp mod depth
    bin[116] = (0b11 & patch[143]) << 5;
    bin[116] += (0b1111 & patch[142]) << 1;
    bin[116] += 0b1 & patch[141];
    bin[117] = patch[144]; // Transpose

    for (size_t i = 0; i < 10; i++) {
        bin[118 + i] = name[i];
    }
}

// Convert an array of 145 1-byte parameters and a 10 character name into
// a packed sysex file, filling it with 32 copies of the same patch
// write the output to the file filename
void tensor_to_bulk_patches(uint8_t values[145], char patchname[11], char* filename) {

    u8 output[4104]; // always the exact same file length
    // Magic numbers for the file header
    output[0] = 0xf0;
    output[1] = 0x43;
    output[2] = 0x00;
    output[3] = 0x09;
    output[4] = 0x20;
    output[5] = 0x00;

    for (size_t i = 0; i < 32; i++) {
        pack_patch(values, patchname, &output[6 + 128*i]);
    }

    u8 checksum = 0;
    for (size_t i = 0; i < 4096; i++) {
        checksum += output[6 + i];
    }
    checksum &= 0b01111111;
    checksum += 0b10000000;
    checksum = ~checksum;
    checksum += 1;

    output[4102] = checksum;
    output[4103] = 0xf7; // Magic value

    FILE* outfile = fopen(filename, "w");
    if (!outfile) {
        fprintf(stderr, "Cannot write to output file\n");
        return;
    }
    fwrite(output, 4104, 1, outfile);
    fclose(outfile);
}


// vvv this one's for testing don't use it vvv
void read_patch() {
    const uint64_t required_nvalues = 145;
    const uint64_t out_values = 156;
    // char* filename = "Dexed_01.syx";
    char* filename = "custombank.syx";

    u8* batch = malloc(4104);
    FILE* file = fopen(filename, "r");
    fread(batch, 4104, 1, file);
    fclose(file);


    // headers and tail[1] are always the same
    u8 header[6];
    u8 patches[128][32];
    u8 tail[2];
    u8 patchbin[128];

    for (size_t i = 0; i < 6; i++) {
        header[i] = batch[i];
    }
    for (size_t j = 0; j < 32; j++) {
        for (size_t i = 0; i < 128; i++) {
            patches[i][j] = batch[j*128 + i + 6];
        }
    }
    tail[0] = batch[4102];
    tail[1] = batch[4103];
    free(batch);

    for (size_t i = 0; i < 6; i++) {
        for (size_t k = 0; k < 17; k++) {
            u8 p = patches[i*6+k][0];
            if (p < 10) {
                printf("0");
            }
            printf("%u ", p);
        }
        printf("\n");
    }

    for (size_t i = 102; i < 118; i++) {
        u8 p = patches[i][0];
        if (p < 0x10) {
            printf("0");
        }
        printf("%x  ", p);
    }
    printf("\n");

    printf("[");
    for (size_t i = 118; i < 128; i++) {
        printf("%c", patches[i][0]);
    }
    printf("]\n");

    u8 checksum = 0;
    for (size_t j = 0; j < 32; j++) {
        for (size_t i = 0; i < 128; i++) {
            checksum += patches[i][j];
        }
    }
    checksum &= 0b01111111;
    checksum += 0b10000000;
    checksum = ~checksum;
    checksum += 1;

    if (checksum == tail[0]) {
        printf("Checksum matches\n");
    }
    else {
        printf("Checksum does not match: 0x%x read\n", tail[0]);
        printf("                         0x%x calculated\n", checksum);
    }
}

int main() {
    u8 patch[145] = {99, 38, 46,  0, 99, 72, 72,  0, 39, 24,  0,  3,  3,  3,
             0,  0, 53,  0,  1,  0, 14, 99, 39, 75, 71, 99, 71, 64,
             0, 39,  0,  0,  3,  3,  2,  0,  2, 81,  0,  1,  0, 14,
            99, 76, 87, 99, 99, 88, 78,  0, 39, 36,  0,  3,  3,  1,
             0,  0, 99,  0,  1,  0, 14, 99, 39, 25, 91, 99, 71, 13,
             0, 39, 39,  0,  3,  3,  0,  0,  0, 85,  0,  1,  0,  7,
            61, 38, 25, 98, 99, 72, 10,  0,  3, 99,  0,  3,  3,  0,
             0,  1, 77,  0,  1,  0,  7, 99, 76, 99, 91, 99, 88, 96,
             0, 39,  0,  0,  0,  3,  0,  0,  0, 99,  0,  2,  0,  7,
             0,  0,  1,  0, 50, 50, 50, 50, 14,  7,  1, 37,  0,  0,
             0,  0,  0,  4, 12};

    tensor_to_bulk_patches(patch, "pumbasoes ", "sysout.sysex");
}