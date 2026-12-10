/* libxl: the non-inline part of the XL runtime library.
 *
 * Everything else in the API is a static inline function in xl_runtime.h;
 * this translation unit gives the archive its symbols and the version query.
 */
#include "xl.h"

unsigned xl_version(void) { return XL_VERSION; }
const char *xl_version_string(void) { return XL_VERSION_STRING; }
