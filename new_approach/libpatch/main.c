#include "sysex.h"
#include <string.h>
#include <time.h>

int main(const int argc, const char** argv) {
    srand(time(0));
    if (argc != 2) {
        printf("Usage: ./test_checksum [path/to/directory]\n");
        return -1;
    }
    char dirname[257];
    strncpy(dirname, argv[1], 256);
    dirname[256] = 0;

    size_t npatches = 0;

    int salt = rand();
    
    Packed_patch_t 
    *patches = load_patches_dir(dirname, -1, UINT64_MAX/4, salt, &npatches);
    printf("Found %lu valid patches in directory.\n", npatches);
    free(patches);
 
    patches = load_patches_dir(dirname, 1, UINT64_MAX/4, salt, &npatches);
    printf("Found %lu valid patches in directory.\n", npatches);
    free(patches);
       
    // double* means = calloc(NSTATS , sizeof(double));
    // double* stds  = calloc(NSTATS, sizeof(double));

    // calc_means_stds(patches, npatches, means, stds);

    // free(patches);
    // FILE* outfile = fopen("stats.txt", "w");

    // double val = 0;
    // for (size_t i = 0; i < NALGOS; i++) {
    //     for (size_t j = 0; j < NPARAMS; j++) {
    //         val = means[NPARAMS*i + j];
    //         if (val > 10) {
    //             fprintf(outfile, "%lf, ", val);
    //         }
    //         else {
    //             fprintf(outfile, "0%lf, ", val);
    //         }
    //     }
    //     fprintf(outfile, "\n");

    //     for (size_t j = 0; j < NPARAMS; j++) {
    //         val = stds[NPARAMS*i + j];
    //         if (val > 10) {
    //             fprintf(outfile, "%lf, ", val);
    //         }
    //         else {
    //             fprintf(outfile, "0%lf, ", val);
    //         }
    //     }
    //     fprintf(outfile, "\n");
    // }

    // fclose(outfile);

    // Sysex_t sysex = {};
    // make_random_sysex(means, stds, &sysex);
    // save_sysex(sysex, "random.syx");
    
    // free(means);
    // free(stds);
}
