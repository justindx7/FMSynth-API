#include "sysex.h"
#include <string.h>

int main(const int argc, const char** argv) {
    if (argc != 2) {
        printf("Usage: ./test_checksum [path/to/directory]\n");
        return -1;
    }
    char dirname[257];
    strncpy(dirname, argv[1], 256);
    dirname[256] = 0;

    const size_t nparams = sizeof(Unpacked_patch_t);
    size_t nfiles = 0;

    Sysex_t *sysexes = load_patches_dir(dirname, &nfiles);
    printf("Found %lu valid input files in directory.\n", nfiles);

    double* means = calloc(nparams*32 , sizeof(double));
    double* stds = calloc(nparams*32 , sizeof(double));

    calc_means_stds(sysexes, nfiles, means, stds);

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

    // Sysex_t out = {};
    // make_random_sysex(means, stds, &out);
    // save_sysex(out, "test.sysex");

    make_random_collection(40000*32, means, stds, "collection.bin");

    free(means);
    free(stds);
}
