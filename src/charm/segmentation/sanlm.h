#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Denoises a column major image in place. Returns non-zero if it ran out of memory or couldn't start its threads.
int anlm(float *ima, int v, int f, int use_rician, const int *dims);

#ifdef __cplusplus
}
#endif
