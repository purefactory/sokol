PROJS_ROOT_DIR ?= ../../..
ifeq ($(MAKECMDGOALS),clean)
clean:
	rm -rf aarch64 arm x86 riscv
else
include $(PROJS_ROOT_DIR)/make.inc
include ../../ewok_gpu.mk
SOKOL_STAGE ?= $(SDK_DIR)
TASK = sokol3d-demo
TASK_OBJS = $(ARCH)/$(HW)/sokol3d_demo.o
TASK_DIR = $(SOKOL_STAGE)/rootfs/apps/$(TASK)
LIB = $(SOKOL_STAGE)/lib/libsokol.a
.DEFAULT_GOAL := all
all: $(TASK_DIR)/$(TASK)

$(TASK_DIR)/$(TASK): $(TASK_OBJS) $(LIB) $(SOKOL_EWOK_GLES_ARCHIVES) \
		$(SDK_DIR)/lib/libewoksys.a \
		$(SDK_DIR)/lib/libx.a \
		$(SDK_DIR)/lib/libgraph.a \
		$(SDK_DIR)/lib/libfont.a \
		$(SDK_DIR)/lib/libewokstl.a \
		$(SDK_DIR)/lib/libopenlibm.a
	@mkdir -p $(TASK_DIR)
	$(LD) -Ttext=100 $(TASK_OBJS) $(LIB) $(SOKOL_EWOK_GLES_ARCHIVES) -o $@ $(LDFLAGS) $(EWOK_LIB_X) $(EWOK_LIB_GRAPH) $(EWOK_LIBC) $(SOKOL_EWOK_GLES_LINK_EXTRA) $(shell $(CC) -print-libgcc-file-name)
	@if [ -d res ]; then cp -R res $(TASK_DIR)/; fi

$(ARCH)/$(HW)/%.o: %.c Makefile
	@mkdir -p $(@D)
	$(CC) -I$(SOKOL_STAGE)/include $(CFLAGS) -std=gnu11 -DDESK_OS_EWOKOS=1 -c $< -o $@

-include $(TASK_OBJS:.o=.d)
endif
.PHONY: all clean
