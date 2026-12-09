#include "stdio.h"
#include "stdint.h"
#include "stdlib.h"
#include "time.h"
#include <stdint.h>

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

uint64_t state = 0;

void randpatch(u8 patch[128]) {
    const u8 randpatch_mask[] = {
    //  R1    R2    R3    R4    L1    L2    L3    L4    BP    LD    RD    RC    DET   KVS   OL    FC    FF
    //  6x oscillators                                                          LC    RS    AMS         M
        0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3f, 0x7f,
        0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3f, 0x7f,
        0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3f, 0x7f,
        0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3f, 0x7f,
        0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3f, 0x7f,
        0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3f, 0x7f,
    //  R1    R2    R3    R4    L1    L2    L3    L4    ALG   OKS   LFS   LFD   LPMD  LAMD  LPMS  TRNSP
    //  1x top level                                          FB                            LFW
        0x00, 0x00, 0x00, 0x00, 0x7f, 0x7f, 0x7f, 0x7f, 0x1f, 0x0f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00,
    //  Name x10
        0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f
    };

    if (state == 0) {
        state = time(0);
    }


    uint64_t *patch64 = (uint64_t*)patch;
    uint64_t *mask64 = (uint64_t*)randpatch_mask;

    for (size_t i = 0; i < 128/8; i++) {
        // xorshift
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;

        patch64[i] = state & mask64[i];
    }

    // Hardcode EG Levels
    // transpose, EG Rates, and OPn EG R4 are also hardcoded but in the mask
    patch[106] = 50;
    patch[107] = 50;
    patch[108] = 50;
    patch[109] = 50;
}


void randpatch_bulk(char* filename, size_t n_patches) {
    FILE* outfile;
    _Sysex_t output;

    if (!(outfile = fopen(filename, "w"))) {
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
        randpatch(&output.patches[i*128]);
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

void randpatch_big_bin_file(const char* filename, const size_t n_patches) {
    FILE* outfile;
    if (!(outfile = fopen(filename, "w"))) {
        fprintf(stderr, "Cannot write to output file\n");
        return;
    }

    for (size_t i = 0; i < n_patches; i++) {
        u8 patch[128];
        randpatch(patch);
        fwrite(patch, 128, 1, outfile);
    }

    fclose(outfile);
}

int main(int argc, const char** argv) {
    if (argc != 2) {
        printf("Usage: ./randompatch [number of random files]\n");
        return -1;
    }

    const size_t n = atoi(argv[1]);

    randpatch_big_bin_file("randpatches.bin", n);

    // for (size_t i = 0; i < n; i++) {
    //     char filename[33]; // If you need more digits than this you're fucked
    //     sprintf(filename, "random%lu.sysex", i);
    //     randpatch_bulk(filename);
    // }
}