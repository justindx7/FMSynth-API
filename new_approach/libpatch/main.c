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

    size_t nfiles = 0;

    Sysex_t *sysexes = load_patches_dir(dirname, &nfiles);
    printf("Found %lu valid input files in directory.\n", nfiles);

    double* means = calloc(NSTATS , sizeof(double));
    double* stds  = calloc(NSTATS, sizeof(double));

    calc_means_stds(sysexes, nfiles, means, stds);

    free(sysexes);

    FILE* outfile = fopen("stats.txt", "w");

    double val = 0;
    for (size_t i = 0; i < NALGOS; i++) {
        for (size_t j = 0; j < NPARAMS; j++) {
            val = means[NPARAMS*i + j];
            if (val > 10) {
                fprintf(outfile, "%lf, ", val);
            }
            else {
                fprintf(outfile, "0%lf, ", val);
            }
        }
        fprintf(outfile, "\n");

        for (size_t j = 0; j < NPARAMS; j++) {
            val = stds[NPARAMS*i + j];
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

    free(means);
    free(stds);
}
