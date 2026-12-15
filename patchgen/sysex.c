#include "sysex.h"
#include <math.h> // sqrt, sin, log

// Returns the size of file "file" in bytes.
// Read offset in file will be reset to where it was before the function,
//  but will change during the function.
size_t fgetsize(FILE* file) {
    fseek(file, 0, SEEK_END);
    size_t size = ftell(file);
    rewind(file);
    return size;
}

// Return the amount of regular files in the directory pointed to by dir.
// The read offset of dir will be 0 after the function returns.
size_t dirsize(DIR *dir) {
    size_t size = 0;
    struct dirent* entry;
    seekdir(dir, 0);
    while ((entry = readdir(dir))) {
        if (entry->d_type == DT_REG) {
            size++;
        }
    }
    seekdir(dir, 0);
    return size;
}

// Take a mean and std and generate two random numbers according to a standard
//  distribution defined by mean and std using the Box-Muller transformation.
// Only returns one output from the B-M algorithm so technically not as performant
//  as possible.
double box_muller(double mean, double std) {
    double u1 = (double)rand() / RAND_MAX;
    double u2 = (double)rand() / RAND_MAX;
    double R = sqrt(-2*log(u1)) * std;
    double T = 2*M_PI*u2;
    return mean + R*sin(T);
}

// Returns 1 if at least 1 oscillator in the patch all null.
// Returns 0 otherwise.
int patch_is_null(const Packed_patch_t *patch) {
    for (size_t o = 0; o < NOSCILLATORS; o++) {
        int osc_is_null = 1;
        u8 *osc = (u8*)&patch->osc[o];
        for (size_t i = 0; i < 17; i++) {
            if (osc[i] != 0) {
                osc_is_null = 0;
            }
        }

        if (osc_is_null) {
            return 1;
        }
    }

    return 0;
}

// Packs the bytes in in_patch into out_patch. If in_name is not NULL it will be
//  used for the name fields in out_patch.
// Otherwise, the out_patch will contain name KeetjeSoes.
void pack_patch(const Unpacked_patch_t *const in_patch, const char in_name[10], Packed_patch_t *out_patch) {
    for (size_t i = 0; i < NOSCILLATORS; i++) {
        // Read 6 oscillators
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

    // Non-oscillator parameters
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

    // Add a name to the patch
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

// Unpacks the patch in_patch into out_patch. If out_name is not NULL it will
//  contain the name from in_patch.
void unpack_patch(const Packed_patch_t *const in_patch, char out_name[NNAME], Unpacked_patch_t *out_patch) {
    const u8 b1 = 0x1;
    const u8 b2 = 0b11;
    const u8 b3 = 0x7;
    const u8 b4 = 0xf;
    const u8 b5 = 0x1f;
    const u8 b7 = 0x7f;
    for (size_t i = 0; i < NOSCILLATORS; i++) {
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
        for (u8 i = 0; i < NNAME; i++) {
            out_name[i] = in_patch->name[i] & b7;
        }
    }
}

// Calculate the checksum of the 4096 data bytes in sysex.
u8 calc_checksum(const Sysex_t *sysex) {
    u8 checksum = 0;
    const u8 *patches = (u8*)sysex->patches;
    for (size_t i = 0; i < NPATCHES*PATCH_NBYTES; i++) {
        checksum -= patches[i];
    }
    checksum &= 0x7f;
    return checksum;
}

// Construct a sysex that contains 32 copies of in_patch, all named in_name.
// If in_name is NULL, the patch will be named KeetjeSoes.
void make_sysex_1(const Unpacked_patch_t in_patch, const char in_name[NNAME], Sysex_t *out_sysex) {
    Packed_patch_t ppatch = {};
    pack_patch(&in_patch, in_name, &ppatch);
    for (size_t i = 0; i < NPATCHES; i++) {
        out_sysex->patches[i] = ppatch;
    }

    // Magic numbers for the file header
    out_sysex->header0 = 0xf0;
    out_sysex->header1 = 0x43;
    out_sysex->header2 = 0x00;
    out_sysex->header3 = 0x09;
    out_sysex->header4 = 0x20;
    out_sysex->header5 = 0x00;
    out_sysex->tail = 0xf7;

    out_sysex->checksum = calc_checksum(out_sysex);
}

// Construct a sysex that contains the 32 patches in in_patches, with names in_name.
// If a name in in_names is NULL, the patch will be named KeetjeSoes.
void make_sysex_32(const Unpacked_patch_t in_patches[NPATCHES], const char in_names[NPATCHES][NNAME], Sysex_t *out_sysex) {
    Packed_patch_t ppatch = {};
    for (size_t i = 0; i < NPATCHES; i++) {
        if (in_names == NULL) {
            pack_patch(&in_patches[i], NULL, &ppatch);
        }
        else {
            pack_patch(&in_patches[i], in_names[i], &ppatch);
        }
        out_sysex->patches[i] = ppatch;
    }

    // Magic numbers for the file header
    out_sysex->header0 = 0xf0;
    out_sysex->header1 = 0x43;
    out_sysex->header2 = 0x00;
    out_sysex->header3 = 0x09;
    out_sysex->header4 = 0x20;
    out_sysex->header5 = 0x00;
    out_sysex->tail = 0xf7;

    out_sysex->checksum = calc_checksum(out_sysex);
}

// Save sysex in_sysex to a file named filename.
void save_sysex(const Sysex_t in_sysex, const char* filename) {
    FILE* outfile;

    if (!(outfile = fopen(filename, "wb"))) {
        fprintf(stderr, "Cannot write to output file\n");
        return;
    }

    fwrite(&in_sysex, sizeof(Sysex_t), 1, outfile);
    fclose(outfile);
}

void py_save_patch(const u8 patch[NPARAMS], const char* filename,
                   const char patchname[NNAME]) {
    Sysex_t sysex = {};
    Unpacked_patch_t upatch = *(Unpacked_patch_t*)patch;
    make_sysex_1(upatch, patchname, &sysex);
    save_sysex(sysex, filename);
}

// Returns -1 on failure, 0 otherwise.
// Reads a sysex file named "filename" and stores its contents in out_sysex.
// The file can either be a proper 4104-byte sysex file that is accepted by the DX7,
//  or just 4096 bytes containing 32 consecutive DX7 patches.
int read_sysex(const char* filename, Sysex_t *out_sysex) {
    FILE* file = NULL;            // File struct to read from file
    size_t filesize = 0;           // Size of the file in bytes
    const u8 proper_tail = 0xf7;  // Magic numbers that should be in file
    const u8 proper_header[6] = {0xf0, 0x43, 0x00, 0x09, 0x20, 0x00};

    if (!(file = fopen(filename, "r"))) {
        return -1;
    }

    filesize = fgetsize(file);
    if (filesize == SYSEX_FILESIZE) {
        fread(out_sysex, sizeof(Sysex_t), 1, file);

        if (out_sysex->header0  != proper_header[0] ||
            out_sysex->header1  != proper_header[1] ||
            out_sysex->header2  != proper_header[2] ||
            out_sysex->header3  != proper_header[3] ||
            out_sysex->header4  != proper_header[4] ||
            out_sysex->header5  != proper_header[5] ||
            out_sysex->tail     != proper_tail      ||
            out_sysex->checksum != calc_checksum(out_sysex)
        ) {
            fclose(file);
            return -1;
        }
    }
    else if (filesize == NPATCHES*PATCH_NBYTES) {
        fread(out_sysex->patches, NPATCHES*PATCH_NBYTES, 1, file);

        out_sysex->header0  = proper_header[0];
        out_sysex->header1  = proper_header[1];
        out_sysex->header2  = proper_header[2];
        out_sysex->header3  = proper_header[3];
        out_sysex->header4  = proper_header[4];
        out_sysex->header5  = proper_header[5];
        out_sysex->tail     = proper_tail;
        out_sysex->checksum = calc_checksum(out_sysex);
    }
    else {
        fclose(file);
        return -1;
    }

    fclose(file);
    return 0;
}