#include "sysex.h"
#include <time.h>   // time(0) for srand()
#include <unistd.h> // chdir
#include <math.h>

// Returns a pointer to an array of nsysexes Sysex_t structs
// The structs will be filled with data from DX7 sysex files that exist in the directory dirname.
// The array is malloc'd, the caller is respoinsible for freeing the array
// Returns NULL on failure
Sysex_t* load_patches_dir(const char* dirname, size_t *nsysexes) {
    DIR *dir;
    struct dirent* entry;
    size_t n = 0;

    if (!(dir = opendir(dirname))) {
        fprintf(stderr, "Could not open directory %s\n", dirname);
        return NULL;
    }

    n = dirsize(dir);

    if (n == 0) {
        fprintf(stderr, "Empty directory\n");
        return NULL;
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
    *nsysexes = i;
    sysexes = (Sysex_t*)realloc(sysexes, i*sizeof(Sysex_t));
    return sysexes;
}

// Calculate the means and standard deviations of "nsysexes" sysex structs in sysexes
// Means and stds are calculated per parameter per algorithm
// The pointers "means" and "stds" should point to arrays of (n_parameters * n_algorithms) doubles
// The mean and std are calculated using an old but efficient method, results are only accurate to a couple (decimal) digits
void calc_means_stds(const Sysex_t *sysexes, const size_t nsysexes, double *means, double *stds) {
    u8 algo = 0;
    Unpacked_patch_t upatch = {};
    const size_t nalgos = 32;
    const size_t nparams = 145;
    size_t n_per_algo[32] = {};

    for (size_t i = 0; i < nsysexes; i++) {
        for (size_t p = 0; p < 32; p++) {
            // Don't count patches that likely aren't functional
            if (patch_is_null(&sysexes[i].patches[p])) {
                continue;
            }

            algo = sysexes[i].patches[p].alg;
            n_per_algo[algo]++;
            unpack_patch(&sysexes[i].patches[p], NULL, &upatch);

            size_t k = n_per_algo[algo];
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

                // This way of doing mean and std doesn't have an amazing accuracy
                // But it's fairly fast and good enough
                double temp = param_value - means[idx];
                stds [idx] += k*temp*temp / (k+1);
                means[idx] += temp / (k+1);
           }
        }
    }

    for (size_t a = 0; a < nalgos; a++) {
        size_t N = n_per_algo[a];
        for (size_t i = 0; i < nparams; i++) {
            // The standard deviation is off by almost exactly sqrt(2)
            // So I added a sqrt(2). I dont know why it's there but it works
            size_t idx = i + a*nparams;
            stds [idx] = sqrt(stds[idx] / (2*N));
        }
    }
}

// Fills out_patch with a random but plausible DX7 patch
// Takes the desired algorithm, as well as arrays of means and stds as calculated by "calc_means_stds"
void make_random_patch(const u8 algo, const double means[], const double stds[], Unpacked_patch_t* out_patch) {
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
    (*(Unpacked_patch_t*)patch_arr).alg = algo;

    *out_patch = *(Unpacked_patch_t*)patch_arr;
}

// Fills out_sysex with 32 randomly generated patches, all with the default name.
// Takes an array of means and an array of stds as calculated by "calc_means_stds"
void make_random_sysex(const double means[], const double stds[], Sysex_t *out_sysex) {
    srand(time(0));

    Unpacked_patch_t upatches[32] = {};
    Unpacked_patch_t upatch = {};

    for (size_t i = 0; i < 32; i++) {
        u8 algo = rand() & 0x1f;
        make_random_patch(algo, means, stds, &upatch);

        for (size_t o = 0; o < 6; o++) {
            upatch.osc[o].l1 = 99;
            upatch.osc[o].l4 = 0;
            upatch.osc[o].ff = 0;
            upatch.osc[o].m = 0;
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

    make_sysex_32(upatches, NULL, out_sysex);
}

void make_random_collection(const size_t n_patches, const double *means, const double *stds, const char* filename) {
    Packed_patch_t *collection = calloc(n_patches, sizeof(Packed_patch_t));
    Packed_patch_t patch = {};
    Unpacked_patch_t upatch = {};
    u8 algo = 0;

    FILE* outfile = fopen(filename, "w");
    if (!outfile) {
        printf("Could not open or create file for collection\n");
        return;
    }

    for (size_t p = 0; p < n_patches; p++) {
        algo = rand() & 0x1f;
        make_random_patch(algo, means, stds, &upatch);
        pack_patch(&upatch, NULL, &patch);
        collection[p] = patch;
    }

    fwrite(collection, sizeof(Packed_patch_t), n_patches, outfile);
    free(collection);
    fclose(outfile);
}