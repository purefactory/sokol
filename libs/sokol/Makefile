PROJS_ROOT_DIR ?= ../../..
ifeq ($(MAKECMDGOALS),clean)
clean:
	rm -rf aarch64 arm x86 riscv
else
include $(PROJS_ROOT_DIR)/make.inc
LIBSOKOL_DIR = ../..
include ../../sources.mk
include ../../ewok_gpu.mk
SOKOL_STAGE ?= $(SDK_DIR)
OBJDIR = $(ARCH)/$(HW)$(if $(filter 1,$(SOKOL_EWOK_GLES)),_gpu,)
OBJS = $(patsubst src/%.c,$(OBJDIR)/%.o,$(SOKOL_CORE) $(SOKOL_EWOK_GLES_SRCS))
LIB = $(SOKOL_STAGE)/lib/libsokol.a
.DEFAULT_GOAL := all
all: $(LIB) install_headers

$(OBJDIR)/%.o: ../../src/%.c ../../sources.mk ../../ewok_gpu.mk Makefile
	@mkdir -p $(@D)
	$(CC) $(SOKOL_INC) $(CFLAGS) -std=gnu11 -DDESK_OS_EWOKOS=1 $(SOKOL_BACKEND_FLAGS) $(SOKOL_EWOK_GLES_CFLAGS) -c $< -o $@

# Native low-level sg_* ABI for apps that own a Vulkan device/swapchain.
# Compile against sibling source headers, never require Vulkan for `all`.
VK_LIB = $(SOKOL_STAGE)/lib/libsokol_gfx_vk.a
gfx-vulkan: $(VK_LIB) install_headers
$(OBJDIR)/gfx_vk.o: ../../src/sokol_impl.c Makefile
	@mkdir -p $(@D)
	$(CC) $(SOKOL_INC) -I$(PROJS_ROOT_DIR)/vulkan/include $(CFLAGS) -std=gnu11 \
		-DDESK_OS_EWOKOS=1 -DSOKOL_VULKAN -c $< -o $@

$(LIB): $(OBJS)
$(VK_LIB): $(OBJDIR)/gfx_vk.o
$(LIB) $(VK_LIB):
	@mkdir -p $(@D)
	@rm -f $@.tmp
	$(AR) rcs $@.tmp $^
	mv $@.tmp $@

install_headers:
	@mkdir -p $(SOKOL_STAGE)/include/sokol
	cp ../../include/sokol/*.h $(SOKOL_STAGE)/include/sokol/
	cp $(SOKOL_VENDOR_DIR)/sokol_gfx.h $(SOKOL_STAGE)/include/sokol/

-include $(OBJS:.o=.d) $(OBJDIR)/gfx_vk.d
endif
.PHONY: all clean install_headers gfx-vulkan
