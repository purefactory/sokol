# Host-only targets shared by the standalone library and the desktop.
SOKOL_HOST_FLAGS = -std=gnu11 -O2 -g -Wall -Wextra -Werror
SOKOL_HOST_OBJS = $(patsubst src/%.c,$(HOST_OUT)/sokol/%.o,$(filter-out src/sokol_impl.c,$(SOKOL_CORE))) $(HOST_OUT)/sokol_impl.o

$(HOST_OUT)/sokol_impl.o: $(LIBSOKOL_DIR)/src/sokol_impl.c $(LIBSOKOL_HDRS) | $(HOST_OUT)
	$(HOST_CC) -std=gnu11 -O2 -g $(SOKOL_BACKEND_FLAGS) $(SOKOL_INC) -c $< -o $@

$(HOST_OUT)/sokol/%.o: $(LIBSOKOL_DIR)/src/%.c $(LIBSOKOL_HDRS)
	@mkdir -p $(@D)
	$(HOST_CC) $(SOKOL_HOST_FLAGS) $(SOKOL_BACKEND_FLAGS) $(SOKOL_INC) -c $< -o $@

$(HOST_OUT)/libsokol.a: $(SOKOL_HOST_OBJS)
	$(AR_HOST) rcs $@ $^

AR_HOST ?= ar
$(HOST_OUT)/test_sokol $(HOST_OUT)/test_world $(HOST_OUT)/test_pass $(HOST_OUT)/test_frame: $(HOST_OUT)/%: $(LIBSOKOL_DIR)/tests/%.c $(HOST_OUT)/libsokol.a $(LIBSOKOL_HDRS)
	$(HOST_CC) $(SOKOL_HOST_FLAGS) -I$(LIBSOKOL_DIR)/include $< $(HOST_OUT)/libsokol.a -lpthread -lm -o $@

$(HOST_OUT)/sokolbench: $(LIBSOKOL_DIR)/bin/sokolbench/sokolbench.c $(HOST_OUT)/libsokol.a $(LIBSOKOL_HDRS)
	$(HOST_CC) $(SOKOL_HOST_FLAGS) -I$(LIBSOKOL_DIR)/include $< $(HOST_OUT)/libsokol.a -lpthread -lm -o $@

$(HOST_OUT)/sokol3d-demo: $(LIBSOKOL_DIR)/apps/sokol3d-demo/sokol3d_demo.c $(HOST_OUT)/libsokol.a $(LIBSOKOL_HDRS)
	$(HOST_CC) $(SOKOL_HOST_FLAGS) -DSOKOL3D_DEMO_STANDALONE -I$(LIBSOKOL_DIR)/include $< $(HOST_OUT)/libsokol.a -lpthread -lm -o $@

GPU_HOST_OUT = $(BUILD)/sdesk-$(shell uname -s | tr A-Z a-z)
GPU_HOST_LIB = $(GPU_HOST_OUT)/release/libsdesk_gpu.a
ifeq ($(shell uname -s),Darwin)
GPU_HOST_OUT = $(BUILD)/sdesk-mac
GPU_HOST_LINK = -framework QuartzCore -framework CoreGraphics -framework Metal -framework Foundation -framework CoreFoundation -lobjc -liconv
else
GPU_HOST_LINK = -ldl
endif
$(GPU_HOST_LIB): $(GPU_DEPS)
	$(GPU_BUILD) --target-dir $(GPU_HOST_OUT)

GPU_HOST_SRCS = $(filter-out %/sokol_impl.c,$(GPU_C_SRCS)) $(HOST_OUT)/sokol_impl.o
$(HOST_OUT)/test_sokol_gpu: $(LIBSOKOL_DIR)/tests/test_sokol_gpu.c
$(HOST_OUT)/test_pass_gpu: $(LIBSOKOL_DIR)/tests/test_pass.c
$(HOST_OUT)/test_frame_gpu: $(LIBSOKOL_DIR)/tests/test_frame.c
$(HOST_OUT)/sokolbench-gpu: $(LIBSOKOL_DIR)/bin/sokolbench/sokolbench.c
$(HOST_OUT)/sokol3d-demo-gpu: $(LIBSOKOL_DIR)/apps/sokol3d-demo/sokol3d_demo.c
$(HOST_OUT)/test_sokol_gpu $(HOST_OUT)/test_pass_gpu $(HOST_OUT)/test_frame_gpu $(HOST_OUT)/sokolbench-gpu $(HOST_OUT)/sokol3d-demo-gpu: $(GPU_HOST_SRCS) $(LIBSOKOL_HDRS) $(GPU_HOST_LIB) | $(HOST_OUT)
	$(HOST_CC) $(SOKOL_HOST_FLAGS) -DSOKOL3D_DEMO_STANDALONE $(GPU_CFLAGS) $(filter %.c %.o,$^) \
		$(GPU_HOST_LIB) $(GPU_HOST_LINK) -lpthread -lm -o $@

.PHONY: test-sokol-gpu test-sokol-native
test-sokol-gpu: $(HOST_OUT)/test_sokol_gpu $(HOST_OUT)/test_pass_gpu $(HOST_OUT)/test_frame_gpu
	$(HOST_OUT)/test_sokol_gpu
	$(HOST_OUT)/test_pass_gpu
	$(HOST_OUT)/test_frame_gpu

test-sokol-native: $(HOST_OUT)/test_world $(HOST_OUT)/test_pass $(HOST_OUT)/test_frame
	$(HOST_OUT)/test_world
	$(HOST_OUT)/test_pass
	$(HOST_OUT)/test_frame
