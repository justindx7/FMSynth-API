#ifndef SYSEX_H
#define SYSEX_H

#include <stdint.h>
#include <stdlib.h>
#include <dirent.h>
#include <stdio.h>
#include <stdbool.h>
/*
 * Functions to take a list of 145 DX7 parameters and write them as a DX7 SYSEX file
 * tensor_to_bulk_patches is intended to be called from python
 *
 * Written by [TODO credits n such]
 *
 * DX7 SYSEX FORMAT
 * https://homepages.abdn.ac.uk/d.j.benson/pages/dx7/sysex-format.txt
 *
 * !!! Manual is wrong for line 116 for the bit packing.
 *  Should be 3 bits for each LPMS and LFW
 */

#define NPARAMS 145             // Number of non-name parameters in a patch
#define NALGOS 32               // Number of algorithms on the DX7
#define NOSCILLATORS 6          // Number of oscillators in a patch
#define NPATCHES 32             // Number of patches in one sysex file
#define PARAM_MAX 99            // Maximum value of parameters on the DX7
#define NNAME 10                // Number of characters in a patch name
#define SYSEX_FILESIZE 4104     // Number of bytes in a DX7 sysex file
#define PATCH_NBYTES 128        // Number of bytes in a (packed) patch
#define NSTATS NALGOS*NPARAMS   // Number of stats collected to generate random patches

typedef uint8_t u8;

// The format of a DX7 sysex file written, matching 1:1 with the bit fields.
// Bitfields are not guaranteed to work on all platforms, but
//  this code was tested on x86_64 and should work on ARM.
// We chose to use bitfields because the alternative is using an array of u8's
//  and manually indexing and bitmasking it, which proved prone to human error.
// We want to be able to initialize a struct as 0 with = {}, so padding
//  has to be explicit.

// A single 17-byte oscillator as represented in a DX7 sysex file.
typedef struct __attribute__((packed)) {
    u8 r1:7,  _0:1,  r2:7,  _1:1,  r3:7,  _2:1,  r4:7,  _3:1;
    u8 l1:7,  _4:1,  l2:7,  _5:1,  l3:7,  _6:1,  l4:7,  _7:1;
    u8 bp:7,  _8:1;
    u8 ld:7,  _9:1;
    u8 rd:7,  _10:1;
    u8 lc:2,  rc:2,  _11:4;
    u8 rs:3,  det:4, _12:1;
    u8 ams:2, kvs:3, _13:3;
    u8 ol:7,  _14:1;
    u8 m:1,   fc:5,  _15:2;
    u8 ff:7,  _16:1;
} _Packed_oscillator_t;

// A single 128-byte patch as represented in a DX7 sysex file.
typedef struct __attribute__((packed)) {
    _Packed_oscillator_t osc[NOSCILLATORS];
    u8 pr1:7,  _0:1,  pr2:7,  _1:1,  pr3:7, _2:1,  pr4:7, _3:1;
    u8 pl1:7,  _4:1,  pl2:7,  _5:1,  pl3:7, _6:1,  pl4:7, _7:1;
    u8 alg:5,  _8:2,  _9:1;
    u8 fb:3,   oks:1, _10:4;
    u8 lfs:7,  _11:1;
    u8 lfd:7,  _12:1;
    u8 lpmd:7, _13:1;
    u8 lamd:7, _14:1;
    u8 lks:1,  lfw:3, lpms:3, _15:1;
    u8 transp:7, _16:1;
    u8 name[NNAME];
} Packed_patch_t;

// A 4104-byte sysex file, as documented in the DX7 manual.
typedef struct __attribute__((packed)) {
    u8 header0;
    u8 header1;
    u8 header2;
    u8 header3;
    u8 header4;
    u8 header5;
    Packed_patch_t patches[NPATCHES];
    u8 checksum;
    u8 tail;
} Sysex_t;

// Like _Packed_oscillator_t, but each value gets its own byte.
typedef struct __attribute__((packed)) {
    u8 r1, r2, r3, r4;
    u8 l1, l2, l3, l4;
    u8 bp;
    u8 ld;
    u8 rd;
    u8 lc;
    u8 rc;
    u8 rs;
    u8 ams;
    u8 kvs;
    u8 ol;
    u8 m;
    u8 fc;
    u8 ff;
    u8 det;
} _Unpacked_oscillator_t;

// Like Packed_patch_t, but each value gets its own byte.
typedef struct __attribute__((packed)) {
    _Unpacked_oscillator_t osc[NOSCILLATORS];
    u8 pr1, pr2, pr3, pr4;
    u8 pl1, pl2, pl3, pl4;
    u8 alg;
    u8 fb;
    u8 oks;
    u8 lfs;
    u8 lfd;
    u8 lpmd;
    u8 lamd;
    u8 lks;
    u8 lfw;
    u8 lpms;
    u8 transp;
} Unpacked_patch_t;

// Check if all structs are the correct amount of bytes
// Because bitfields can be non-portable
int structsize_check();

// Returns the size of file "file" in bytes.
// Read offset in file will be reset to where it was before the function,
//  but will change during the function.
size_t fgetsize(FILE* file);

// Return the amount of regular files in the directory pointed to by dir.
// The read offset of dir will be 0 after the function returns.
size_t dirsize(DIR *dir);

// Take a mean and std and generate two random numbers according to a standard
//  distribution defined by mean and std using the Box-Muller transformation.
// Only returns one output from the B-M algorithm so technically not as fast
//  as possible.
double box_muller(double mean, double std);

// Returns 1 if at least 1 oscillator in the patch all null.
// Returns 0 otherwise.
int patch_is_null(const Packed_patch_t *patch);

// Packs the bytes in in_patch into out_patch. If in_name is not NULL it will be
//  used for the name fields in out_patch.
// Otherwise, the out_patch will contain name KeetjeSoes.
void pack_patch(const Unpacked_patch_t *const in_patch,
                const char in_name[NNAME], Packed_patch_t *out_patch);

// Unpacks the patch in_patch into out_patch. If out_name is not NULL it will
//  contain the name from in_patch.
void unpack_patch(const Packed_patch_t *const in_patch, char out_name[NNAME],
                  Unpacked_patch_t *out_patch);

// Calculate the checksum of the 4096 data bytes in sysex.
u8 calc_checksum(const Sysex_t *sysex);

// Make a sysex that contains 32 copies of in_patch, all named in_name.
// If in_name is NULL, the patch will be named KeetjeSoes.
void make_sysex_1(const Unpacked_patch_t in_patch, const char in_name[NNAME],
                  Sysex_t *out_sysex);

// Make a sysex that contains the 32 patches in in_patches, with names in_name.
// If a name in in_names is NULL, the patch will be named KeetjeSoes.
void make_sysex_32(const Unpacked_patch_t in_patches[NPATCHES],
                   const char in_names[NPATCHES][NNAME], Sysex_t *out_sysex);

// Save sysex in_sysex to a file named filename.
void save_sysex(const Sysex_t in_sysex, const char* filename);

// Returns -1 on failure, 0 otherwise.
// Reads a sysex file named "filename" and stores its contents in out_sysex.
// The file can either be a proper 4104-byte sysex file that is accepted by
//  the DX7, or just 4096 bytes containing 32 consecutive DX7 patches.
int read_sysex(const char* filename, Sysex_t *out_sysex);

// Find the 32-bit hash of the 128-byte packed patch ppatch.
// Uses a "salt" (not really a salt) as the start value of the hash.
// Uses Jenkins' one_at_a_time hash algorithm.
uint64_t hash_patch(const u8 ppatch[128], const uint64_t salt);

// Returns a pointer to an array of nsysexes Sysex_t structs.
// The structs will be filled with data from DX7 sysex files that exist in the
//  directory dirname.
// The array is malloc'd, the caller is respoinsible for freeing the array.
// Returns NULL on failure.
Packed_patch_t* load_patches_dir(const char* dirname, 
                                 const int8_t split_over_under, 
                                 const uint64_t threshold,
                                 const uint64_t salt,
                                 size_t *npatches);

// Calculate the means and standard deviations of "nsysexes" sysex structs in
//  the array "sysexes".
// Means and stds are calculated per parameter per algorithm.
// The pointers "means" and "stds" should point to arrays
//  of (n_parameters * n_algorithms) doubles.
// The mean and std are calculated using an old but efficient method,
//  results are only accurate to a couple (decimal) digits.
void calc_means_stds(const Packed_patch_t *patches, const size_t npatches,
                     double means[NSTATS], double stds[NSTATS]);

// Fills out_patch with a random but plausible DX7 patch.
// Takes the desired algorithm, as well as arrays of means and stds as
//  calculated by "calc_means_stds".
void make_random_patch(const u8 algo,
                       const double means[NSTATS], const double stds[NSTATS],
                       Unpacked_patch_t* out_patch);

// Fills out_sysex with 32 randomly generated patches, all with the default name.
// Takes an array of means and an array of stds as calculated by calc_means_stds.
void make_random_sysex(const double means[NSTATS], const double stds[NSTATS],
                       Sysex_t *out_sysex);

// Wrapper that calls make_sysex_1 and save_sysex in succession,
//  meant to be called from Python.
void py_save_patch(const u8 patch[NPARAMS], const char* filename,
                   const char patchname[NNAME]);

// Wrapper that calls load_patches_dir and calc_means_stds in succession,
//  meant to be called from Python.
void py_dir_to_stats(const char* dirname, const double split, 
                     const _Bool lower_split, const uint64_t salt,
                     double means[NSTATS], double stds[NSTATS]);

// Wrapper for make_random_patch that randomizes algo with rand() and gives
//  an array instead of a struct. Gives both an unpacked and packed version of
//  the patch in out_upatch and out_ppatch respectively.
// Meant to be called from Python.
void py_random_patch(const int8_t algo,
                     const double means[NSTATS], const double stds[NSTATS], 
                     u8 out_ppatch[PATCH_NBYTES], u8 out_upatch[NPARAMS]);

#endif