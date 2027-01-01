# Drop this directory into projects/sokol or pass PROJS_ROOT_DIR explicitly.
PROJS_ROOT_DIR ?= ..
override PROJS_ROOT_DIR := $(abspath $(PROJS_ROOT_DIR))
# Command-line assignments in MAKEFLAGS take precedence over exported values.
# Resolve relative paths once, before descending through libs/ and bin/.
PROJECT_ARGS = PROJS_ROOT_DIR="$(PROJS_ROOT_DIR)" $(if $(SOKOL_STAGE),SOKOL_STAGE="$(abspath $(SOKOL_STAGE))")
DIRS = libs bin apps
BUILD ?= build
HOST_OUT ?= $(BUILD)/host
HOST_CC ?= cc
CARGO ?= cargo
.DEFAULT_GOAL := all

ifneq ($(wildcard $(PROJS_ROOT_DIR)/make.inc),)
all: $(DIRS)
else
all: host
endif

bin apps: libs
$(DIRS):
	@$(MAKE) -C $@ $(PROJECT_ARGS)

gfx-vulkan: $(if $(filter all libs bin,$(MAKECMDGOALS)),libs)
	@$(MAKE) -C libs/sokol $(PROJECT_ARGS) gfx-vulkan

include sources.mk
include host.mk
$(HOST_OUT):
	@mkdir -p $@

host: $(HOST_OUT)/libsokol.a $(HOST_OUT)/sokolbench $(HOST_OUT)/sokol3d-demo
test: test-sokol-native $(HOST_OUT)/test_sokol
	$(HOST_OUT)/test_sokol
demo-verify: $(HOST_OUT)/sokol3d-demo
	$< --verify --width 640 --height 360 --frames 5 $(ARGS)
bench: $(HOST_OUT)/sokolbench
	$< $(ARGS)
bench-gpu: $(HOST_OUT)/sokolbench-gpu
	$< $(ARGS)

clean:
	@for dir in $(DIRS); do $(MAKE) -C $$dir clean || exit 1; done
	rm -rf build

.PHONY: all clean host test bench bench-gpu gfx-vulkan $(DIRS)
