# The embedding project may point at this directory or a sibling checkout.
LIBSOKOL_DIR ?= .
SOKOL_VENDOR_DIR ?= $(LIBSOKOL_DIR)/third_party/sokol
SOKOL_INC = -I$(LIBSOKOL_DIR)/include -I$(LIBSOKOL_DIR)/src -I$(SOKOL_VENDOR_DIR)
SOKOL_BACKEND_FLAGS ?= -DSOKOL_DUMMY_BACKEND
SOKOL_CORE = src/sokol_impl.c src/sokol_desk.c src/sokol_scene.c src/sokol_matrix.c \
             src/sokol_world.c src/sokol_pass.c src/frame_cache.c \
             src/backends/backend_sw_neon.c src/backends/backend_hw_probes.c
LIBSOKOL_SRCS = $(addprefix $(LIBSOKOL_DIR)/,$(SOKOL_CORE))
LIBSOKOL_HDRS = $(wildcard $(LIBSOKOL_DIR)/include/sokol/*.h $(LIBSOKOL_DIR)/src/*.h $(LIBSOKOL_DIR)/src/backends/*.h \
                $(SOKOL_VENDOR_DIR)/*.h $(SOKOL_VENDOR_DIR)/util/*.h)
GPU_DIR = $(LIBSOKOL_DIR)/gpu
GPU_DEPS = $(GPU_DIR)/Cargo.toml $(GPU_DIR)/Cargo.lock $(wildcard $(GPU_DIR)/src/*.rs $(GPU_DIR)/src/*.wgsl)
GPU_BUILD = $(CARGO) build --locked --release --manifest-path $(GPU_DIR)/Cargo.toml
GPU_CFLAGS = -DSDESK_NATIVE_GPU $(SOKOL_BACKEND_FLAGS) $(SOKOL_INC)
GPU_C_SRCS = $(LIBSOKOL_SRCS) $(LIBSOKOL_DIR)/src/backends/backend_gpu.c
