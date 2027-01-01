PROJS_ROOT_DIR ?= ../../..
ifeq ($(MAKECMDGOALS),clean)
clean:
	rm -rf aarch64 arm x86 riscv
else
include $(PROJS_ROOT_DIR)/make.inc
SOKOL_STAGE ?= $(SDK_DIR)
TASK = sokolbench
TASK_OBJS = $(ARCH)/$(HW)/$(TASK).o
TASK_DIR = $(SOKOL_STAGE)/rootfs/bin
LIB = $(SOKOL_STAGE)/lib/libsokol.a
.DEFAULT_GOAL := all
all: $(TASK_DIR)/$(TASK)
$(TASK_DIR)/$(TASK): $(TASK_OBJS) $(LIB) $(SDK_DIR)/lib/libewoksys.a $(SDK_DIR)/lib/libopenlibm.a
	@mkdir -p $(@D)
	$(LD) -Ttext=100 $(TASK_OBJS) $(LIB) -o $@ $(LDFLAGS) -lg2dclient $(EWOK_LIBC) $(shell $(CC) -print-libgcc-file-name)

$(ARCH)/$(HW)/%.o: %.c Makefile
	@mkdir -p $(@D)
	$(CC) -I$(SOKOL_STAGE)/include $(CFLAGS) -std=gnu11 -c $< -o $@

-include $(TASK_OBJS:.o=.d)
endif
.PHONY: all clean
