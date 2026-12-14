#include "sysex.h"
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <unistd.h>
#include <math.h>

size_t fgetsize(FILE* file) {
    fseek(file, 0, SEEK_END);
    size_t size = ftell(file);
    rewind(file);
    return size;
}

// Take a mean and std and generate two random numbers according to a
// standard distribution defined by mean and std
// using the Box-Muller transformation
// Only returns one output from the B-M algorithm so technically not as performant as possible
double box_muller(double mean, double std) {
    double u1 = (double)rand() / RAND_MAX;
    double u2 = (double)rand() / RAND_MAX;
    double R = sqrt(-2*log(u1)) * std; // ln is called log in math.h
    double T = 2*M_PI*u2;
    return mean + R*cos(T);
}

void pack_patch(const Unpacked_patch_t *const in_patch, const char in_name[10], Packed_patch_t *out_patch) {
    for (size_t i = 0; i < 6; i++) {
        const _Unpacked_oscillator_t *in = &in_patch->osc[i];
        _Packed_oscillator_t *out = &out_patch->osc[i];

        out->r1 = in->r1;
        out->r2 = in->r2;
        out->r3 = in->r3;
        out->r4 = in->r4;
        out->l1 = in->l1;
        out->l2 = in->l2;
        out->l3 = in->l3;
        out->l4 = in->l4;

        out->bp = in->bp;
        out->ld = in->ld;
        out->rd = in->rd;

        out->lc = in->lc;
        out->rc = in->rc;
        out->rs = in->rs;
        out->det = in->det;
        out->ams = in->ams;
        out->kvs = in->kvs;
        out->ol = in->ol;
        out->m = in->m;
        out->fc = in->fc;
        out->ff = in->ff;
    }

    out_patch->pr1 = in_patch->pr1;
    out_patch->pr2 = in_patch->pr2;
    out_patch->pr3 = in_patch->pr3;
    out_patch->pr4 = in_patch->pr4;
    out_patch->pl1 = in_patch->pl1;
    out_patch->pl2 = in_patch->pl2;
    out_patch->pl3 = in_patch->pl3;
    out_patch->pl4 = in_patch->pl4;
    out_patch->alg = in_patch->alg;

    out_patch->fb = in_patch->fb;
    out_patch->oks = in_patch->oks;
    out_patch->lfs = in_patch->lfs;
    out_patch->lfd = in_patch->lfd;
    out_patch->lpmd = in_patch->lpmd;
    out_patch->lamd = in_patch->lamd;

    out_patch->lks = in_patch->lks;
    out_patch->lfw = in_patch->lfw;
    out_patch->lpms = in_patch->lpms;

    out_patch->transp = in_patch->transp;

    if (in_name != NULL) {
        for (size_t i = 0; i < 10; i++) {
            out_patch->name[i] = in_name[i];
        }
    }
    else {
        // My wonder ful cat Keetje Soes
        out_patch->name[0] = 'K';
        out_patch->name[1] = 'e';
        out_patch->name[2] = 'e';
        out_patch->name[3] = 't';
        out_patch->name[4] = 'j';
        out_patch->name[5] = 'e';
        out_patch->name[6] = 'S';
        out_patch->name[7] = 'o';
        out_patch->name[8] = 'e';
        out_patch->name[9] = 's';
    }
}

void unpack_patch(const Packed_patch_t *const in_patch, char out_name[10], Unpacked_patch_t *out_patch) {
    const u8 b1 = 0x1;
    const u8 b2 = 0b11;
    const u8 b3 = 0x7;
    const u8 b4 = 0xf;
    const u8 b5 = 0x1f;
    const u8 b7 = 0x7f;
    for (size_t i = 0; i < 6; i++) {
        const _Packed_oscillator_t *in = &in_patch->osc[i];
        _Unpacked_oscillator_t *out = &out_patch->osc[i];

        out->r1 = in->r1 & b7;
        out->r2 = in->r2 & b7;
        out->r3 = in->r3 & b7;
        out->r4 = in->r4 & b7;
        out->l1 = in->l1 & b7;
        out->l2 = in->l2 & b7;
        out->l3 = in->l3 & b7;
        out->l4 = in->l4 & b7;

        out->bp = in->bp & b7;
        out->ld = in->ld & b7;
        out->rd = in->rd & b7;

        out->lc = in->lc & b2;
        out->rc = in->rc & b2;
        out->rs = in->rs & b3;
        out->det = in->det & b4;
        out->ams = in->ams & b2;
        out->kvs = in->kvs & b3;
        out->ol = in->ol & b7;
        out->m = in->m & b1;
        out->fc = in->fc & b5;
        out->ff = in->ff & b7;
    }

    out_patch->pr1 = in_patch->pr1 & b7;
    out_patch->pr2 = in_patch->pr2 & b7;
    out_patch->pr3 = in_patch->pr3 & b7;
    out_patch->pr4 = in_patch->pr4 & b7;
    out_patch->pl1 = in_patch->pl1 & b7;
    out_patch->pl2 = in_patch->pl2 & b7;
    out_patch->pl3 = in_patch->pl3 & b7;
    out_patch->pl4 = in_patch->pl4 & b7;
    out_patch->alg = in_patch->alg & b7;

    out_patch->fb = in_patch->fb & b3;
    out_patch->oks = in_patch->oks & b1;
    out_patch->lfs = in_patch->lfs & b7;
    out_patch->lfd = in_patch->lfd & b7;
    out_patch->lpmd = in_patch->lpmd & b7;
    out_patch->lamd = in_patch->lamd & b7;

    out_patch->lks = in_patch->lks & b1;
    out_patch->lfw = in_patch->lfw & b3;
    out_patch->lpms = in_patch->lpms & b3;

    out_patch->transp = in_patch->transp & b7;

    if (out_name != NULL) {
        for (u8 i = 0; i < 10; i++) {
            out_name[i] = in_patch->name[i] & b7;
        }
    }
}

u8 calc_checksum(const Sysex_t *sysex) {
    u8 checksum = 0;
    const u8 *patches = (u8*)sysex->patches;
    for (size_t i = 0; i < 4096; i++) {
        checksum -= patches[i];
    }
    checksum &= 0x7f;
    return checksum;
}

void make_sysex_1(const Unpacked_patch_t patch, const char name[10], Sysex_t *out) {
    Packed_patch_t ppatch = {};
    pack_patch(&patch, name, &ppatch);
    for (size_t i = 0; i < 32; i++) {
        out->patches[i] = ppatch;
    }

    // Magic numbers for the file header
    out->header0 = 0xf0;
    out->header1 = 0x43;
    out->header2 = 0x00;
    out->header3 = 0x09;
    out->header4 = 0x20;
    out->header5 = 0x00;
    out->tail = 0xf7;

    out->checksum = calc_checksum(out);
}

void make_sysex_32(const Unpacked_patch_t patch[32], const char name[10], Sysex_t *out) {
    Packed_patch_t ppatch = {};
    for (size_t i = 0; i < 32; i++) {
        pack_patch(&patch[i], name, &ppatch);
        out->patches[i] = ppatch;
    }

    // Magic numbers for the file header
    out->header0 = 0xf0;
    out->header1 = 0x43;
    out->header2 = 0x00;
    out->header3 = 0x09;
    out->header4 = 0x20;
    out->header5 = 0x00;
    out->tail = 0xf7;

    out->checksum = calc_checksum(out);
}

void save_sysex(const Sysex_t sysex, const char* filename) {
    FILE* outfile;

    if (!(outfile = fopen(filename, "wb"))) {
        fprintf(stderr, "Cannot write to output file\n");
        return;
    }

    fwrite(&sysex, sizeof(Sysex_t), 1, outfile);
    fclose(outfile);
}

// Returns -1 on failure, 0 otherwise
int read_sysex(const char* filename, Sysex_t *sysex) {
    FILE* file = NULL;            // File struct to read from file
    u8 checksum = 0;              // Manually calculated checksum
    const u8 proper_tail = 0xf7;  // Magic numbers that should be in file
    const u8 proper_header[6] = {0xf0, 0x43, 0x00, 0x09, 0x20, 0x00};

    if (!(file = fopen(filename, "r"))) {
        // printf("\tCannot open file\n");
        return -1;
    }

    // TODO: add support for other ways to pack patches
    if (fgetsize(file) != 4104) {
        // printf("\tExpected file size of exactly 4104 bytes\n");
        fclose(file);
        return -1;
    }

    fread(sysex, sizeof(Sysex_t), 1, file);
    fclose(file);

    if (sysex->header0 != proper_header[0] ||
        sysex->header1 != proper_header[1] ||
        sysex->header2 != proper_header[2] ||
        sysex->header3 != proper_header[3] ||
        sysex->header4 != proper_header[4] ||
        sysex->header5 != proper_header[5]
    ) {
        // printf("\tHeader does not match in file\n");
        return -1;
    }

    if (sysex->tail != proper_tail) {
        // printf("\tTail does not match in file\n");
        return -1;
    }

    checksum = calc_checksum(sysex);
    if (checksum != sysex->checksum) {
        // printf("\tChecksum does not match in file\n");
        return -1;
    }

    return 0;
}

size_t dirsize(DIR *dir) {
    return 4806;
    size_t size = 0;
    struct dirent* entry;
    while ((entry = readdir(dir))) {
        if (entry->d_type != DT_REG) {
            continue;
        }
        size++;
    }
    return size;
}


Sysex_t *load_patches_dir(const char* dirname, size_t *nfiles) {
    DIR *dir;
    struct dirent* entry;
    size_t n = 0;

    if (!(dir = opendir(dirname))) {
        fprintf(stderr, "Could not open directory %s\n", dirname);
        return 0;
    }

    n = dirsize(dir);

    if (n == 0) {
        fprintf(stderr, "Empty directory\n");
        return 0;
    }

    Sysex_t *sysexes = (Sysex_t*)malloc(n * sizeof(Sysex_t));

    chdir(dirname);
    size_t i = 0;
    while ((entry = readdir(dir))) {
        if (entry->d_type != DT_REG) {
            continue;
        }

        Sysex_t sysex = {};
        if (read_sysex(entry->d_name, &sysex) == 0) {
            sysexes[i] = sysex;
            i++;
        }
    }
    chdir("..");

    closedir(dir);
    *nfiles = i;
    sysexes = (Sysex_t*)realloc(sysexes, i*sizeof(Sysex_t));
    return sysexes;
}


void count_stats(const Sysex_t *sysexes, size_t nfiles, double *means, double *stds) {
    u8 algo = 0;
    Unpacked_patch_t upatch = {};
    const size_t nalgos = 32;
    const size_t nparams = 145;

    for (size_t i = 0; i < nfiles; i++) {
        for (size_t p = 0; p < 32; p++) {
            algo = sysexes[i].patches[p].alg;
            unpack_patch(&sysexes[i].patches[p], NULL, &upatch);

            for (size_t v = 0; v < nparams; v++) {
                u8 param_value = ((u8*)&upatch)[v];
                size_t idx = nparams*algo + v;
                // For some reason some parameters can be >99 which is impossible
                // But it's there in the dataset
                // I'm guessing the top bit is corrupt and should be 0
                // Which is ominous because that implies there's more
                // corrupt bits we can't detect
                if (param_value > 99) {
                    param_value &= 0x3f;
                }

                means[idx] += param_value;
                stds [idx] += param_value * param_value;
           }
        }
    }

    for (size_t i = 0; i < nalgos*nparams; i++) {
        means[i] /= nparams*nalgos;
        stds[i] = sqrt(fabs((stds[i] / (nparams*nalgos)) - (means[i]*means[i])));
    }
}


Unpacked_patch_t make_random_patch(u8 algo, double means[], double stds[]) {
    const size_t nparams = sizeof(Unpacked_patch_t);
    u8 patch_arr[sizeof(Unpacked_patch_t)] = {};
    for (size_t i = 0; i < nparams; i++) {
        double mean = means[algo*nparams + i];
        double std = stds[algo*nparams + i];
        patch_arr[i] = box_muller(mean, std);
        if (patch_arr[i] > 99) {
            patch_arr[i] = 99;
        }
    }

    return *(Unpacked_patch_t*)patch_arr;
}

void make_random_sysex(double means[], double stds[], Sysex_t *out) {
    Unpacked_patch_t upatches[32];
    for (size_t i = 0; i < 32; i++) {
        u8 algo = rand() & 0x1f;
        Unpacked_patch_t upatch = make_random_patch(algo, means, stds);

        for (size_t o = 0; o < 6; o++) {
            upatch.osc[o].l1 = 99;
            upatch.osc[o].l4 = 0;
        }
        upatch.pl1 = 50;
        upatch.pl2 = 50;
        upatch.pl3 = 50;
        upatch.pl4 = 50;
        upatch.pr1 = 0;
        upatch.pr2 = 0;
        upatch.pr3 = 0;
        upatch.pr4 = 0;
        upatch.transp = 24;
        upatch.alg = algo;

        upatches[i] = upatch;
    }



    make_sysex_32(upatches, NULL, out);
}


// u8 patch_values[145] = {
//         99, 38, 46,  0, 99, 72, 72,  0, 39, 24,  0,  3,  3,  3,  0,  0, 53,  0,  1,  0, 14,
//         99, 39, 75, 71, 99, 71, 64,  0, 39,  0,  0,  3,  3,  2,  0,  2, 81,  0,  1,  0, 14,
//         99, 76, 87, 99, 99, 88, 78,  0, 39, 36,  0,  3,  3,  1,  0,  0, 99,  0,  1,  0, 14,
//         99, 39, 25, 91, 99, 71, 13,  0, 39, 39,  0,  3,  3,  0,  0,  0, 85,  0,  1,  0,  7,
//         61, 38, 25, 98, 99, 72, 10,  0,  3, 99,  0,  3,  3,  0,  0,  1, 77,  0,  1,  0,  7,
//         99, 76, 99, 91, 99, 88, 96,  0, 39,  0,  0,  0,  3,  0,  0,  0, 99,  0,  2,  0,  7,
//          0,  0,  1,  0, 50, 50, 50, 50, 14,  7,  1, 37,  0,  0,  0,  0,  0,  4, 12
// };

// const u8 randpatch_mask[] = {
// //                                            00
// //  R1    R2    R3    R4    L1    L2    L3    L4    BP    LD    RD    RC    DET   KVS   OL    FC    FF
// //  6x oscillators                                                          LC    RS    AMS   M
//     0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3e, 0x7f,
//     0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3e, 0x7f,
//     0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3e, 0x7f,
//     0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3e, 0x7f,
//     0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3e, 0x7f,
//     0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00, 0x7f, 0x7f, 0x7f, 0x0f, 0x7f, 0x1f, 0x7f, 0x3e, 0x7f,
// //  R1    R2    R3    R4    L1    L2    L3    L4    ALG   OKS   LFS   LFD   LPMD  LAMD  LPMS  TRNSP
// //  1x top level                                          FB                            LFW
//     0x00, 0x00, 0x00, 0x00, 0x7f, 0x7f, 0x7f, 0x7f, 0x1f, 0x0f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x00,
// //    50    50    50    50                                                                      50
// //  Name x10
//     0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f
// };



int main(const int argc, const char** argv) {
    if (argc != 2) {
        printf("Usage: ./test_checksum [path/to/directory]\n");
        return -1;
    }

    srand(time(0));

    char dirname[257];
    strncpy(dirname, argv[1], 256);
    dirname[256] = 0;

    const size_t nparams = sizeof(Unpacked_patch_t);
    size_t nfiles = 0;

    Sysex_t *sysexes = load_patches_dir(dirname, &nfiles);
    printf("Read %lu files.\n", nfiles);

    double* means = calloc(nparams*32 , sizeof(double));
    double* stds = calloc(nparams*32 , sizeof(double));

    count_stats(sysexes, nfiles, means, stds);

    free(sysexes);

    FILE* outfile = fopen("stats.txt", "w");

    double val = 0;
    for (size_t i = 0; i < 32; i++) {
        for (size_t j = 0; j < nparams; j++) {
            val = means[nparams*i + j];
            if (val > 10) {
                fprintf(outfile, "%lf, ", val);
            }
            else {
                fprintf(outfile, "0%lf, ", val);
            }
        }
        fprintf(outfile, "\n");

        for (size_t j = 0; j < nparams; j++) {
            val = stds[nparams*i + j];
            if (val > 10) {
                fprintf(outfile, "%lf, ", val);
            }
            else {
                fprintf(outfile, "0%lf, ", val);
            }
        }
        fprintf(outfile, "\n");
    }

    fclose(outfile);

    Sysex_t out = {};

    make_random_sysex(means, stds, &out);
    save_sysex(out, "test.sysex");

    free(means);
    free(stds);
}
