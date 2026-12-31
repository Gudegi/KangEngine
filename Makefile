.PHONY: smoke build build_all build_cuda build_smokes build_smokes_cuda build_current build_debug build_release build_relWithDebInfo \
        build_usd build_usd_debug build_python build_python_debug \
        build_python_cuda build_usd_python build_usd_python_debug build_wheel \
        web_toolchain build_web build_web_physx build_web_demos run_web run_web_physx run2_web run2_web_physx \
        validate_web pack_web clean_web \
        wheel pack_wheel \
        validate_physx_gpu validate_physx_gpu_cpp validate_fixed_update_gpu \
        validate_sim_visual_batch \
        check_python_api_style validate_python_api validate_render_component \
        validate_wheel \
        docs docs_full docs_html docs_gallery docs_source docs_graphics test_docs docs_clean pack_docs verify_docs validate_docs deploy_docs \
        docs_first_run docs_editor docs_navigation docs_candidate docs_editions docs_gpu docs_release docs_update docs_published \
        run run2 run_debug run_release run_relWithDebInfo \
        clean_all clean_debug clean_release clean_relWithDebInfo

BUILD_DIR := build
RELEASE_DIR := $(BUILD_DIR)/release
DEBUG_DIR := $(BUILD_DIR)/debug
REL_DIR := $(BUILD_DIR)/relWithDebInfo
WHEEL_DIR := $(BUILD_DIR)/wheel
WHEEL_OUTPUT_DIR ?= python/dist/release
EXECUTABLE := KangEngine
PYTHON ?= python/.venv/bin/python
WEB_PYTHON := $(if $(wildcard $(PYTHON)),$(PYTHON),python3)
WEB_PORT ?= 8000
WEB_PHYSX_PORT ?= 8001
WEB_OUTPUT_DIR ?= build/web/dist
SUITE ?= all
UV ?= uv
UNAME_S := $(shell uname -s)
DEFAULT_CMAKE_FLAGS := -DUSE_CUDA_INTEROP=OFF -DKANGENGINE_BUILD_SMOKES=OFF
CUDA_TOOLKIT_ROOT ?= /usr/local/cuda
PHYSX_CUDA_BIN_PLATFORM ?= linux.x86_64
PHYSX_SDK_DIR ?= $(HOME)/Physics/PhysX/physx
ifeq ($(UNAME_S),Linux)
WHEEL_PHYSX_FLAGS := --physx-runtime $(PHYSX_SDK_DIR)/bin/$(PHYSX_CUDA_BIN_PLATFORM)/release --physx-license licenses/PhysX/LICENSE
WHEEL_VALIDATION_FLAGS := --gpu-smoke
endif
CUDA_INTEROP_CMAKE_FLAGS := -DUSE_CUDA_INTEROP=ON -DKANGENGINE_BUILD_SMOKES=OFF -DCUDAToolkit_ROOT=$(CUDA_TOOLKIT_ROOT) -DCUDAToolkit_NVCC_EXECUTABLE=$(CUDA_TOOLKIT_ROOT)/bin/nvcc -DPHYSX_BIN_PLATFORM=$(PHYSX_CUDA_BIN_PLATFORM)

# Easy workflow
# 1. make build_all
# 2. make run2

# configure + build + copy compile_commands
# $(1): preset, $(2): build dir, $(3): extra cmake flags
define do_build
	cmake --preset=$(1) $(DEFAULT_CMAKE_FLAGS) $(3)
	cmake --build $(2)
	@cp -f $(2)/compile_commands.json $(BUILD_DIR)/compile_commands.json 2>/dev/null || true
endef

define do_cuda_build
	cmake --preset=$(1) $(CUDA_INTEROP_CMAKE_FLAGS) $(3)
	cmake --build $(2)
	@cp -f $(2)/compile_commands.json $(BUILD_DIR)/compile_commands.json 2>/dev/null || true
endef

# build C++ + CPU + no USD
build:
	$(call do_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=OFF -DIS_PYTHON_LIB=OFF)

ifeq ($(UNAME_S),Linux)
# build Python + CUDA + local USD
build_all:
	$(call do_cuda_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=ON -DIS_PYTHON_LIB=ON -DKANGENGINE_USD_PROVIDER=local)
else
# build Python + CPU + local USD
build_all:
	$(call do_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=ON -DIS_PYTHON_LIB=ON -DKANGENGINE_USD_PROVIDER=local)
endif

# build C++ + CUDA + no USD
build_cuda:
	$(call do_cuda_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=OFF -DIS_PYTHON_LIB=OFF)

# build C++ smokes + CPU + no USD
build_smokes:
	$(call do_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=OFF -DIS_PYTHON_LIB=OFF -DKANGENGINE_BUILD_SMOKES=ON)

# build C++ smokes + CUDA + no USD
build_smokes_cuda:
	$(call do_cuda_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=OFF -DIS_PYTHON_LIB=OFF -DKANGENGINE_BUILD_SMOKES=ON)

build_current:
	cmake --build $(RELEASE_DIR)

# build C++ + CPU + no USD + Debug
build_debug:
	$(call do_build,vcpkg-debug,$(DEBUG_DIR),-DUSE_USD=OFF -DIS_PYTHON_LIB=OFF)

# build C++ + CPU + no USD + Release
build_release: build

# build C++ + CPU + no USD + RelWithDebInfo
build_relWithDebInfo:
	$(call do_build,vcpkg-relWithDebInfo,$(REL_DIR),-DUSE_USD=OFF -DIS_PYTHON_LIB=OFF)

# build C++ + CPU + local USD
build_usd:
	$(call do_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=ON -DIS_PYTHON_LIB=OFF -DKANGENGINE_USD_PROVIDER=local)

# build C++ + CPU + local USD + Debug
build_usd_debug:
	$(call do_build,vcpkg-debug,$(DEBUG_DIR),-DUSE_USD=ON -DIS_PYTHON_LIB=OFF -DKANGENGINE_USD_PROVIDER=local)

# build Python + CPU + no USD
build_python:
	$(call do_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=OFF -DIS_PYTHON_LIB=ON)

# build Python + CPU + no USD + Debug
build_python_debug:
	$(call do_build,vcpkg-debug,$(DEBUG_DIR),-DUSE_USD=OFF -DIS_PYTHON_LIB=ON)

# build Python + CUDA + no USD
build_python_cuda:
	$(call do_cuda_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=OFF -DIS_PYTHON_LIB=ON)

# Share one SDK installation even when building both viewers with make -j.
web_toolchain:
	bash web/scripts/build.sh setup

build_web build_web_physx: web_toolchain
	@PHYSX_SDK_DIR="$(PHYSX_SDK_DIR)" bash web/scripts/build.sh $@

# Keep the published example separate from recordings in the local viewer.
GALLERY_PYTHON = PYTHONPATH=python $(UV) run --project python --inexact --extra remote-viewer --extra motion-matching python

build_web_demos: web_toolchain
	@PHYSX_SDK_DIR="$(PHYSX_SDK_DIR)" bash web/scripts/build.sh $@
	@grep -q '^IS_PYTHON_LIB:BOOL=ON$$' $(RELEASE_DIR)/CMakeCache.txt 2>/dev/null || \
		{ echo "Configure Python with make build_python or make build_usd_python first." >&2; exit 1; }
	cmake --build $(RELEASE_DIR) --target _kangengine -j 4
	@cmake -E copy_if_different assets/objects/ball.xml assets/objects/box.xml python/kangengine/assets/objects/
	$(GALLERY_PYTHON) web/scripts/docs_demos.py $(DEMO_FLAGS)

validate_web: build_web_demos
	cmake --build build/web/viewer --target scene_viewer -j 4
	cmake --build build/web/physx --target scene_viewer physx_step -j 4
	@"$(WEB_PYTHON)" web/tests/check_viewer_builds.py
	$(UV) run --project python --inexact --extra remote-viewer python python/scripts/run_smokes.py --suite web
	@"$(WEB_PYTHON)" web/scripts/docs_candidate.py --record-web

run2_web: build_web
run2_web_physx: build_web_physx

run_web run2_web:
	@"$(WEB_PYTHON)" web/scripts/serve.py --port $(WEB_PORT)

run_web_physx run2_web_physx:
	@"$(WEB_PYTHON)" web/scripts/serve.py --physics --port $(WEB_PHYSX_PORT)

pack_web:
	@"$(WEB_PYTHON)" web/scripts/package_demo.py --output "$(WEB_OUTPUT_DIR)" $(if $(WEB_CLIP),--clip "$(WEB_CLIP)")

# Run the current build without changing its configuration.
smoke:
	$(PYTHON) python/scripts/run_smokes.py $(foreach suite,$(SUITE),--suite $(suite))

validate_physx_gpu: build_python_cuda
	$(PYTHON) python/scripts/run_smokes.py --suite physx-gpu

validate_physx_gpu_cpp: build_smokes_cuda
	$(PYTHON) python/scripts/run_smokes.py --suite physx-gpu-cpp

validate_fixed_update_gpu: build_python_cuda
	$(PYTHON) python/scripts/run_smokes.py --suite fixed-update-gpu

validate_sim_visual_batch: build_python
	$(PYTHON) python/scripts/run_smokes.py --suite sim-visual-batch

check_python_api_style:
	$(PYTHON) python/scripts/check_binding_style.py

validate_python_api: check_python_api_style build_python
	PYTHONPYCACHEPREFIX=/tmp/kangengine-pycache $(PYTHON) -m py_compile \
		python/kangengine/__init__.py \
		python/kangengine/app/__init__.py \
		python/kangengine/app/application.py \
		python/kangengine/animation/*.py \
		python/kangengine/material/__init__.py \
		python/kangengine/material/materials.py \
		python/kangengine/physics/__init__.py \
		python/kangengine/physics/wrappers.py \
		python/kangengine/render/__init__.py \
		python/kangengine/sim/__init__.py \
		python/kangengine/sim/world.py \
		python/kangengine/sim/sensor.py \
		python/kangengine/terrain/__init__.py \
		python/kangengine/terrain/heightfield.py \
		python/kangengine/motion_module/__init__.py \
		python/kangengine/motion_module/editor.py \
		python/kangengine/motion_module/modules.py
	$(PYTHON) python/scripts/run_smokes.py --suite python-api

# Keep the full workflow sequential even with make -j. 
# wheel macOS CPU / Linux CUDA + vcpkg USD
wheel:
	$(MAKE) build_wheel
	$(MAKE) pack_wheel
	$(MAKE) validate_wheel

# Package the existing build and prepare final platform wheels.
pack_wheel:
	$(PYTHON) python/scripts/wheel/pack_wheel.py --python $(PYTHON) --uv $(UV) \
		--expect-usd $(WHEEL_PHYSX_FLAGS) --usd-runtime $(WHEEL_DIR)/vcpkg_installed \
		--extension $(WHEEL_DIR)/python/kangengine/_kangengine.so \
		--output-dir $(WHEEL_OUTPUT_DIR)

# Validate the exact artifacts recorded by pack_wheel without rebuilding them.
validate_wheel:
	$(PYTHON) python/scripts/wheel/validate_wheel.py --python $(PYTHON) --uv $(UV) \
		--expect-usd $(WHEEL_VALIDATION_FLAGS) --wheel-dir $(WHEEL_OUTPUT_DIR)

validate_render_component: build_python
	$(PYTHON) python/scripts/run_smokes.py --suite render-component

# build Python + CPU + local USD
build_usd_python:
	$(call do_build,vcpkg,$(RELEASE_DIR),-DUSE_USD=ON -DIS_PYTHON_LIB=ON -DKANGENGINE_USD_PROVIDER=local)

# build Python + CPU + local USD + Debug
build_usd_python_debug:
	$(call do_build,vcpkg-debug,$(DEBUG_DIR),-DUSE_USD=ON -DIS_PYTHON_LIB=ON -DKANGENGINE_USD_PROVIDER=local)

ifeq ($(UNAME_S),Linux)
# build wheel CUDA + vcpkg USD
build_wheel:
	$(call do_cuda_build,wheel-vcpkg,$(WHEEL_DIR),-DUSE_USD=ON -DIS_PYTHON_LIB=ON)
else
# build wheel CPU + vcpkg USD
build_wheel:
	$(call do_build,wheel-vcpkg,$(WHEEL_DIR),-DUSE_USD=ON -DIS_PYTHON_LIB=ON)
endif

# Documentation
DOCS_PYTHON = PYTHONPATH=python $(UV) run --project python --inexact --extra docs python

docs_source:
	$(DOCS_PYTHON) docs/tests/check_examples.py --source-only

docs_html:
	$(DOCS_PYTHON) docs/tests/check_examples.py
	$(DOCS_PYTHON) docs/tests/build_docs.py

# Export before Sphinx copies the thumbnails and listings, even under make -j.
docs: DEMO_FLAGS = --posters
docs: build_web_demos
	$(MAKE) docs_html
	$(MAKE) pack_docs

docs_gallery: docs_full

docs_full:
	$(MAKE) docs DEMO_FLAGS="--posters --force"
	$(GALLERY_PYTHON) web/tests/gallery_parity.py
	$(GALLERY_PYTHON) web/tests/matching_smoke.py
	$(MAKE) test_docs
	$(MAKE) validate_docs
	$(MAKE) docs_navigation

docs_graphics:
	$(DOCS_PYTHON) docs/tests/check_examples.py --graphics

# The C++ smoke build turns off the Python bindings, so run it last.
docs_gpu:
	@test "$(UNAME_S)" = Linux || { echo "Requires Linux with an NVIDIA GPU." >&2; exit 1; }
	nvidia-smi --query-gpu=name,driver_version --format=csv
	$(MAKE) validate_physx_gpu
	$(DOCS_PYTHON) docs/tests/check_examples.py --include sim_gpu_contact_sensor.py
	KANGENGINE_TEST_PHYSX_GPU=1 KANGENGINE_TEST_D6_GPU=1 PYTHONPATH=python \
		$(UV) run --project python --inexact --extra docs --with pytest python -m pytest -q -rs \
		python/tests/test_articulation_joint_forces.py::test_joint_wrench_sensor \
		python/tests/test_d6.py::test_world_d6_wrench_sensor \
		python/tests/test_motion_library.py python/tests/terrain/test_raycast.py \
		python/tests/geometry/test_ray_batch.py python/tests/physics/test_gpu_property_updates.py
	$(MAKE) validate_physx_gpu_cpp

docs_first_run:
	$(DOCS_PYTHON) docs/tests/first_run.py

docs_editor:
	$(DOCS_PYTHON) docs/tests/editor_walkthrough.py

docs_navigation: verify_docs
	$(UV) run --project python --inexact --extra remote-viewer python web/tests/docs_navigation_smoke.py

docs_candidate: verify_docs
	@test -n "$(DOCS_STABLE)" || { echo "Specify the verified tag with DOCS_STABLE=x.y.z." >&2; exit 1; }
	@"$(WEB_PYTHON)" web/scripts/docs_candidate.py --stable "$(DOCS_STABLE)"

docs_editions:
	$(UV) run --project python --inexact --extra remote-viewer python web/tests/docs_editions_smoke.py

docs_published:
	$(UV) run --project python --inexact --extra remote-viewer python web/tests/docs_editions_smoke.py --published

test_docs:
	@test -f docs/sphinx/_build/html/index.html || { echo "Run make docs first." >&2; exit 1; }
	$(DOCS_PYTHON) -m unittest discover -s docs/tests -v -b

# Package, test and publish the same inputs without rebuilding them.
pack_docs:
	@"$(WEB_PYTHON)" web/scripts/pack_docs.py
	$(DOCS_PYTHON) docs/tests/check_site.py --packaged build/docs

verify_docs:
	@test -f build/docs/index.html || { echo "Run make pack_docs first." >&2; exit 1; }
	@"$(WEB_PYTHON)" web/scripts/verify_site.py build/docs
	$(DOCS_PYTHON) docs/tests/check_site.py --packaged build/docs

validate_docs: verify_docs
	$(UV) run --project python --inexact --extra remote-viewer python python/scripts/run_smokes.py --suite web-site

# Use the committed posters and run the browser checks one at a time.
docs_release:
	@test -n "$(VERSION)" || { echo "Usage: make docs_release VERSION=x.y.z" >&2; exit 1; }
	@"$(WEB_PYTHON)" docs/tests/release_docs.py "$(VERSION)" --uv "$(UV)"
	$(MAKE) docs DEMO_FLAGS=
	$(MAKE) -j1 test_docs validate_docs docs_navigation deploy_docs DOCS_STABLE="$(VERSION)"

# Rebuild the guides without compiling or running the viewers.
docs_update:
	$(MAKE) docs_html
	$(MAKE) pack_docs
	@"$(WEB_PYTHON)" web/scripts/docs_candidate.py --update-stable

# Assemble and verify the versioned site. Publication is always manual.
deploy_docs: verify_docs
	@"$(WEB_PYTHON)" web/scripts/docs_candidate.py --prepare "$(DOCS_STABLE)"
	$(MAKE) docs_editions

docs_clean:
	rm -rf docs/sphinx/_build build/docs

# Run commands
run: run_release

# Build and run
run2: build_current
	$(MAKE) run_release

run_debug:
	./$(DEBUG_DIR)/$(EXECUTABLE)

run_release:
	./$(RELEASE_DIR)/$(EXECUTABLE)

run_relWithDebInfo:
	./$(REL_DIR)/$(EXECUTABLE)

# Clean commands
clean_all:
	rm -rf ./$(BUILD_DIR)

clean_debug:
	rm -rf ./$(DEBUG_DIR)

clean_release:
	rm -rf ./$(RELEASE_DIR)

clean_web:
	rm -rf build/web/viewer build/web/physx build/web/demos build/web/dist build/web/docs-demo.kclip build/web/gallery build/web/docs-demos.json

clean_relWithDebInfo:
	rm -rf ./$(REL_DIR)
