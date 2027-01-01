/* sokol_impl.c — Single translation unit compiling upstream Sokol headers.
 *
 * Keeps third_party/sokol/ 100% pristine while selecting the active sokol_gfx
 * backend at build time (SOKOL_VULKAN / SOKOL_GLES3 / SOKOL_WGPU / SOKOL_METAL
 * / SOKOL_GLCORE, defaulting to SOKOL_DUMMY_BACKEND for portable zero-dep
 * builds where SW_NEON or runtime-probed backends drive pixel output).
 */
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmissing-prototypes"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif

#if !defined(SOKOL_GLCORE) && !defined(SOKOL_GLES3) && !defined(SOKOL_D3D11) && \
    !defined(SOKOL_METAL) && !defined(SOKOL_WGPU) && !defined(SOKOL_VULKAN) && \
    !defined(SOKOL_DUMMY_BACKEND)
#define SOKOL_DUMMY_BACKEND
#endif

#define SOKOL_GFX_IMPL
#include "sokol_gfx.h"

#if defined(DESK_OS_EWOKOS)
#include <ewoksys/klog.h>
#include "sokol_log.h"
void slog_func(const char* tag, uint32_t log_level, uint32_t log_item,
               const char* message, uint32_t line_nr, const char* filename,
               void* user_data) {
    (void)user_data;
    klog("[sokol:%s L%u #%u %s:%u] %s\n",
         tag ? tag : "gfx", log_level, log_item,
         filename ? filename : "", line_nr, message ? message : "");
}
#else
#define SOKOL_LOG_IMPL
#include "sokol_log.h"
#endif

#if !defined(DESK_OS_EWOKOS)
#define SOKOL_TIME_IMPL
#include "sokol_time.h"
#endif

#define SOKOL_SHAPE_IMPL
#include "util/sokol_shape.h"

#define SOKOL_CMDBUF_IMPL
#include "util/sokol_cmdbuf.h"

#define SOKOL_COLOR_IMPL
#include "util/sokol_color.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
