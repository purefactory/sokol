# ewok_gpu.mk — Shared native EwokOS hardware GPU (EGL + GLES2 / PGL_G3D) gate.
#
# Auto-enables the native hardware GPU backend (src/backends/backend_ewok_gles.c)
# on EwokOS GPU boards (PGL_G3D=yes: raspi5, raspix, 8gen3, orin.nano, orin.nx,
# mtt.e300, strix.halo) whenever projects/opengl has staged libEGL.a + libGLESv2.a
# into $(SOKOL_GLES_LIB_DIR).
#
# Override explicitly on the command line:
#   SOKOL_EWOK_GLES=1  force-enable (requires libEGL.a + libGLESv2.a)
#   SOKOL_EWOK_GLES=0  force-disable (pure AArch64 NEON SW build)
#   SOKOL_GLES_LIB_DIR=/path/to/lib  override libEGL.a/libGLESv2.a lookup dir
#   SOKOL_GLES_INC_DIR=/path/to/inc  override EGL/GLES2 header lookup dir

SOKOL_GLES_LIB_DIR ?= $(SDK_DIR)/lib
SOKOL_GLES_INC_DIR ?= $(if $(wildcard $(SDK_DIR)/include/GLES2/gl2.h),$(SDK_DIR)/include,$(PROJS_ROOT_DIR)/opengl/libs/gles/include)

ifeq ($(SOKOL_EWOK_GLES),)
ifeq ($(PGL_G3D),yes)
ifneq ($(and $(wildcard $(SOKOL_GLES_LIB_DIR)/libEGL.a),$(wildcard $(SOKOL_GLES_LIB_DIR)/libGLESv2.a)),)
SOKOL_EWOK_GLES := 1
endif
endif
endif
SOKOL_EWOK_GLES ?= 0

ifeq ($(SOKOL_EWOK_GLES),1)
SOKOL_EWOK_GLES_CFLAGS := -DSDESK_EWOK_GLES=1 -I$(SOKOL_GLES_INC_DIR)
SOKOL_EWOK_GLES_SRCS   := src/backends/backend_ewok_gles.c
SOKOL_EWOK_GLES_ARCHIVES := $(SOKOL_GLES_LIB_DIR)/libEGL.a $(SOKOL_GLES_LIB_DIR)/libGLESv2.a
SOKOL_EWOK_GLES_LINK_EXTRA := -lcxx
else
SOKOL_EWOK_GLES_CFLAGS :=
SOKOL_EWOK_GLES_SRCS   :=
SOKOL_EWOK_GLES_ARCHIVES :=
SOKOL_EWOK_GLES_LINK_EXTRA :=
endif
