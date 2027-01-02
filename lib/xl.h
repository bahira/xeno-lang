/* SPDX-License-Identifier: MIT
 * libxl - the versioned public header of the XL runtime library.
 *
 * The runtime is header-only (static inline), so including this header gives
 * you the whole API. The static archive (libxl.a) carries only the non-inline
 * entry points declared at the bottom; build it with lib/build_libxl.py.
 *
 * Define XL_INCLUDE_ALL_RUNTIME before including this header to pull in all
 * bundled runtime/ headers in a single include.
 *
 * Keep XL_VERSION_* in step with xlc.__version__.
 */
#ifndef XL_H
#define XL_H

#include "../runtime/xl_runtime.h"

#ifdef XL_INCLUDE_ALL_RUNTIME
#include "../runtime/xl_assignment.h"
#include "../runtime/xl_gf2.h"
#include "../runtime/xl_kv_gauge.h"
#include "../runtime/xl_lie_so3.h"
#include "../runtime/xl_mind_loop.h"
#include "../runtime/xl_quad_mmr.h"
#include "../runtime/xl_qubo_bnb.h"
#include "../runtime/xl_qubo_decomp.h"
#include "../runtime/xl_se2_pga.h"
#include "../runtime/xl_se3_planner.h"
#include "../runtime/xl_siphash.h"
#include "../runtime/xl_tans11.h"
#include "../runtime/xl_v04.h"
#include "../runtime/xl_v04_bucket_xpv4.h"
#endif /* XL_INCLUDE_ALL_RUNTIME */

#define XL_VERSION_MAJOR 2
#define XL_VERSION_MINOR 9
#define XL_VERSION_PATCH 0
#define XL_VERSION ((XL_VERSION_MAJOR << 16) | (XL_VERSION_MINOR << 8) | XL_VERSION_PATCH)
#define XL_VERSION_STRING "2.9.0"

#ifdef __cplusplus
extern "C" {
#endif

unsigned xl_version(void);            /* == XL_VERSION */
const char *xl_version_string(void);  /* == XL_VERSION_STRING */

#ifdef __cplusplus
}
#endif

#endif /* XL_H */
