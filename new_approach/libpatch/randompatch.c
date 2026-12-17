#include "sysex.h"
#include <time.h>   // time(0) for srand()
#include <unistd.h> // chdir
#include <math.h>

// Find the 32-bit hash of the 128-byte packed patch ppatch.
// Uses a "salt" (not really a salt) as the start value of the hash.
// Uses Jenkins' one_at_a_time hash algorithm.
inline uint64_t hash_patch(const u8 patch_bytes[128], const uint64_t salt) {
    uint64_t hash = salt; /* init value */
    
    for (size_t i = 0; i < PATCH_NBYTES; i++) {
        hash = ((hash << 5) + hash) + patch_bytes[i];
    }
    for (size_t i = 0; i < sizeof(uint64_t); i++) {
        hash = ((hash << 5) + hash) + ((u8*)&salt)[i];
    }
    return hash;
}


// Returns a pointer to an array of nsysexes Sysex_t structs.
// The structs will be filled with data from DX7 sysex files that exist in the
//  directory dirname.
// The array is malloc'd, the caller is respoinsible for freeing the array.
// Returns NULL on failure.
// The function can also ignore a number of patches to generate only a train
//  or test set. Each patch is hashed into a 32-bit unsigned integer. If the integer
//  is above/below threshold it is ignored. If split_over_under > 0 it ignores patches
//  under threshold, if split_over_under < 0 it ignores patches over threshold, and
//  if split_over_under == 0 it ignores threshold and accepts all patches.
Packed_patch_t* load_patches_dir(const char* dirname, 
    const int8_t split_over_under, const uint64_t threshold, const uint64_t salt,
    size_t *npatches) 
{
    DIR *dir;
    struct dirent* entry;
    size_t dir_size = 0;

    if (!(dir = opendir(dirname))) {
        fprintf(stderr, "Could not open directory %s\n", dirname);
        *npatches = 0;
        return NULL;
    }

    dir_size = dirsize(dir);

    if (dir_size == 0) {
        fprintf(stderr, "Empty directory\n");
        *npatches = 0;
        return NULL;
    }

    Packed_patch_t *patches = (Packed_patch_t*)
                                malloc(dir_size*NPATCHES*PATCH_NBYTES);
    Sysex_t sysex = {};
    Packed_patch_t *patch;
    size_t np = 0;
    
    // char cwd[PATH_MAX]; 
    // getcwd(cwd, PATH_MAX);
    chdir(dirname);
    uint64_t phash;
    
    while ((entry = readdir(dir))) {
        if (entry->d_type != DT_REG) {
            continue;
        }

        if (read_sysex(entry->d_name, &sysex) == 0) {
            for (size_t p = 0; p < NPATCHES; p++) {
                patch = &sysex.patches[p];
                if (split_over_under == 0) {
                    patches[np] = *patch;
                    np++;
                    continue;
                }
                
                phash = hash_patch((u8*)patch, salt);
                
                // printf("%s hash: %u\t(%i)\n", entry->d_name, phash, (phash > threshold));
                
                if ((split_over_under < 0 && phash <  threshold) ||
                    (split_over_under > 0 && phash >= threshold)
                   ) {
                    patches[np] = *patch;
                    np++;
                }
            }
        }
    }
    // chdir(cwd);
    chdir("..");

    closedir(dir);
    *npatches = np;
    patches = (Packed_patch_t*)realloc(patches, np*PATCH_NBYTES);
    return patches;
}

// Calculate the means and standard deviations of "nsysexes" sysex structs
//  in the array "sysexes".
// Means and stds are calculated per parameter per algorithm.
// The pointers "means" and "stds" should point to arrays
//  of (n_parameters * n_algorithms) doubles.
// The mean and std are calculated using an old but efficient method,
//  results are only accurate to a couple (decimal) digits.
void calc_means_stds(const Packed_patch_t *patches, const size_t npatches,
                     double means[NSTATS], double stds[NSTATS])
{
    u8 algo = 0;
    Unpacked_patch_t upatch = {};
    size_t n_per_algo[NALGOS] = {};

    for (size_t p = 0; p < npatches; p++) {
        // Don't count patches that likely aren't functional
        if (patch_is_null(&patches[p])) {
            continue;
        }

        algo = patches[p].alg;
        n_per_algo[algo]++;
        unpack_patch(&patches[p], NULL, &upatch);

        size_t k = n_per_algo[algo];
        for (size_t v = 0; v < NPARAMS; v++) {
            u8 param_value = ((u8*)&upatch)[v];
            size_t idx = NPARAMS*algo + v;
            // For some reason some parameters can be >99 which is impossible
            // But it's there in the dataset
            // I'm guessing the top bit is corrupt and should be 0
            // Which is ominous because that implies there's more
            // corrupt bits we can't detect
            if (param_value > 99) {
                param_value &= 0x3f;
            }

            // This way of doing mean and std doesn't
            //  have an amazing accuracy
            // But it's fairly fast and good enough
            double temp = param_value - means[idx];
            stds [idx] += k*temp*temp / (k+1);
            means[idx] += temp / (k+1);
        }
    }
    
    for (size_t a = 0; a < NALGOS; a++) {
        for (size_t i = 0; i < NPARAMS; i++) {
            // The standard deviation is off by almost exactly sqrt(2)
            // So I added a sqrt(2). I dont know why it's there but it works
            size_t idx = i + a*NPARAMS;
            stds [idx] = sqrt(stds[idx] / (2*n_per_algo[a]));
        }
    }
}

// Fills out_patch with a random but plausible DX7 patch.
// Takes the desired algorithm, as well as arrays of means and stds as
//  calculated by "calc_means_stds".
void make_random_patch(const u8 algo,
                       const double means[NSTATS], const double stds[NSTATS],
                       Unpacked_patch_t* out_patch)
{
    u8 patch_arr[NPARAMS] = {};

    for (size_t i = 0; i < NPARAMS; i++) {
        double mean = means[algo*NPARAMS + i];
        double std = stds[algo*NPARAMS + i];
        patch_arr[i] = box_muller(mean, std);
        if (patch_arr[i] > PARAM_MAX) {
            patch_arr[i] = PARAM_MAX;
        }
    }
    (*(Unpacked_patch_t*)patch_arr).alg = algo;

    *out_patch = *(Unpacked_patch_t*)patch_arr;
}

// Fills out_sysex with 32 randomly generated patches, all with the default name.
// Takes an array of means and an array of stds as calculated by calc_means_stds.
void make_random_sysex(const double means[NSTATS], const double stds[NSTATS],
                       Sysex_t *out_sysex)
{
    srand(time(0));

    Unpacked_patch_t upatches[NPATCHES] = {};
    Unpacked_patch_t upatch = {};

    for (size_t i = 0; i < NPATCHES; i++) {
        u8 algo = rand() & 0x1f;
        make_random_patch(algo, means, stds, &upatch);

        for (size_t o = 0; o < NOSCILLATORS; o++) {
            upatch.osc[o].l1 = PARAM_MAX;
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

// Wrapper for make_random_patch that randomizes algo with rand() and returns
//  an array instead of a Unpacked_patch_t.
// Intended to be called from Python.
void py_random_patch(const int8_t desired_algo,
                     const double means[NSTATS], const double stds[NSTATS], 
                     u8 out_ppatch[PATCH_NBYTES], u8 out_upatch[NPARAMS])
{
    srand(time(0));
    Unpacked_patch_t *upatch = (Unpacked_patch_t*)out_upatch;
    u8 algo = desired_algo;
    if (algo >= NALGOS) {
        algo = rand() % 0x1f;
    }
    make_random_patch(algo, means, stds, upatch);

    for (size_t o = 0; o < NOSCILLATORS; o++) {
        upatch->osc[o].l1 = PARAM_MAX;
        upatch->osc[o].l4 = 0;
        upatch->osc[o].ff = 0;
        upatch->osc[o].m = 0;
    }
    upatch->pl1 = 50;
    upatch->pl2 = 50;
    upatch->pl3 = 50;
    upatch->pl4 = 50;
    upatch->pr1 = 0;
    upatch->pr2 = 0;
    upatch->pr3 = 0;
    upatch->pr4 = 0;
    upatch->transp = 24;
    upatch->alg = algo;
    
    Packed_patch_t *ppatch = (Packed_patch_t*)out_ppatch;
    pack_patch(upatch, NULL, ppatch);
}

// Wrapper that calls load_patches_dir and calc_means_stds in succession,
//  to be called from Python.
// Split is a number 0 < split < 1 that can split the data into two parts,
//  with abs(split) being the (approximate) fraction of patches that are kept.
// If split_side is true the lower "split" fraction of tests is kept, if false
//  the higher fraction is kept. If split <= 0 or split >= 1 it is ignored and
//  the full dataset is used. I dont like the way we split but it's this or
//  rewrite the entire architecture.
void py_dir_to_stats(const char* dirname, const double split, 
                     const _Bool lower_split, const uint64_t salt,
                     double means[NSTATS], double stds[NSTATS])
{
    Packed_patch_t *patches = NULL;
    size_t npatches;

    if (split <= 0. || split >= 1.) {
        patches = load_patches_dir(dirname, 0, 0, salt, &npatches);
    }
    else {
        uint64_t threshold = UINT64_MAX * split;
        int8_t over_under = 1;
        if (lower_split) {
            over_under = -1;
        }
        patches = load_patches_dir(dirname, over_under, threshold, salt, &npatches);
    }
    
    if (patches) {
        calc_means_stds(patches, npatches, means, stds);
    }

    printf("Npatches: %lu\n", npatches);
    free(patches);
}

// Wrapper that calls make_sysex_1 and save_sysex in succession,
//  meant to be called from Python.
void py_save_patch(const u8 patch[NPARAMS], const char* filename,
                   const char patchname[NNAME]) {
    Sysex_t sysex = {};
    Unpacked_patch_t upatch = *(Unpacked_patch_t*)patch;
    make_sysex_1(upatch, patchname, &sysex);
    save_sysex(sysex, filename);
}