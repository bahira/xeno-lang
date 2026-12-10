/* libxl - the versioned public header of the XL runtime library.
 *
 * The runtime is header-only (static inline), so including this header gives
 * you the whole API. The static archive (libxl.a) carries only the non-inline
 * entry points declared at the bottom; build it with lib/build_libxl.py.
 *
 * Keep XL_VERSION_* in step with the release (docs/RELEASE_v0.1.md).
 */
#ifndef XL_H
#define XL_H

#include "../runtime/xl_runtime.h"

#define XL_VERSION_MAJOR 0
#define XL_VERSION_MINOR 1
#define XL_VERSION_PATCH 0
#define XL_VERSION ((XL_VERSION_MAJOR << 16) | (XL_VERSION_MINOR << 8) | XL_VERSION_PATCH)
#define XL_VERSION_STRING "0.1.0"

unsigned xl_version(void);            /* == XL_VERSION */
const char *xl_version_string(void);  /* == XL_VERSION_STRING */

#endif /* XL_H */
