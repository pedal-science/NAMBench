# NAMBench conformance build.
#
# This is NOT the benchmark. The benchmark is the Xcode project generated from
# project.yml: one process, one in-RAM model, one in-RAM audio file, four
# frameworks built through one target template so that nothing but the engine
# can differ between two measured numbers. Nothing here reproduces that, and no
# timing produced by a binary built from this file is a result.
#
# What this file is for is the other half of the question. The engines are
# arithmetic, and arithmetic is portable in a way that `xcodebuild` is not. This
# build takes the same engine sources to Linux, Windows and Android, and to
# x86_64 as well as AArch64, under GCC, Clang and MSVC, and asks two things:
#
#   1. does it still compile, and
#   2. does it still compute the same audio.
#
# Both are checked by Tools/nam_conformance.cpp and Scripts/compare-conformance.py.
#
# Symbol collisions are avoided the same way the Xcode build avoids them, by a
# different means. There, four dynamic frameworks each hide their own nam::
# symbols behind -fvisibility=hidden and export one prefixed C API. Here, each
# variant becomes its own *executable*, so two definitions of nam::wavenet never
# meet in the first place. The consequence is that cross-variant comparison
# happens between processes, through the output files the driver writes, rather
# than in one address space.
#
# Usage:
#   cmake -S . -B build-conformance -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-conformance --parallel 4
#   ctest --test-dir build-conformance --output-on-failure
#
# vendor/ must be populated first: ./Scripts/fetch-vendor.sh

cmake_minimum_required(VERSION 3.20)

project(NAMBenchConformance LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(NB_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(NB_VENDOR "${NB_ROOT}/vendor")

# ---------------------------------------------------------------------------
# vendor/ is fetched, not committed. Fail with the command to run rather than
# with three hundred lines of missing-header errors.
# ---------------------------------------------------------------------------
foreach(_required
	"${NB_VENDOR}/upstream/NAM/wavenet/a2_fast.cpp"
	"${NB_VENDOR}/planar/NAM/wavenet/a2_planar.cpp"
	"${NB_VENDOR}/planar/NAM/wavenet/a2_planar_avx2.cpp"
	"${NB_VENDOR}/eigen/Eigen/Dense"
	"${NB_VENDOR}/upstream/Dependencies/nlohmann/json.hpp")
	if(NOT EXISTS "${_required}")
		message(FATAL_ERROR
			"missing ${_required}\n"
			"  vendor/ is fetched at pinned commits and is not committed. Run:\n"
			"      ./Scripts/fetch-vendor.sh")
	endif()
endforeach()

# ---------------------------------------------------------------------------
# Architecture.
#
# Both kernel labs are hand-written NEON: candidate kernels compared for
# bit-identity against a2_fast, the reference. A scalar fallback for them
# would be a fiction that proves nothing, so the lab variants are
# AArch64-only.
# ---------------------------------------------------------------------------
# Order matters. On an Apple Silicon host CMAKE_SYSTEM_PROCESSOR reads arm64
# even when CMAKE_OSX_ARCHITECTURES asks for an x86_64 cross-build, so the
# explicit target settings have to be consulted first or an x86_64 build would
# try to compile the NEON labs.
if(DEFINED ANDROID_ABI AND NOT ANDROID_ABI STREQUAL "")
	set(NB_TARGET_ARCH "${ANDROID_ABI}")
elseif(DEFINED CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_OSX_ARCHITECTURES STREQUAL "")
	set(NB_TARGET_ARCH "${CMAKE_OSX_ARCHITECTURES}")
elseif(MSVC AND DEFINED CMAKE_GENERATOR_PLATFORM AND NOT CMAKE_GENERATOR_PLATFORM STREQUAL "")
	set(NB_TARGET_ARCH "${CMAKE_GENERATOR_PLATFORM}")
else()
	set(NB_TARGET_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
endif()

if(NB_TARGET_ARCH MATCHES "^(aarch64|arm64|ARM64|arm64-v8a|arm64e)$")
	set(NB_AARCH64 ON)
else()
	set(NB_AARCH64 OFF)
endif()

# 32-bit ARM, which is its own target rather than "not AArch64": the RK3288 in
# the HeadRush Core and Prime is a quad Cortex-A17, ARMv7-A, with NEON and
# VFPv4 but only 16 Q registers and no by-element FMA. Sources/A32Engines is the
# lab for it.
if(NB_TARGET_ARCH MATCHES "^(armv7l|armv7-a|armv7ve|armv7|armhf|armeabi-v7a|arm)$")
	set(NB_ARMV7 ON)
else()
	set(NB_ARMV7 OFF)
endif()

# x86_64 with AVX2+FMA. The lab is Sources/X64Engines; the architecture flags
# below are a correctness setting the same way -mfpu=neon-vfpv4 is for ARMv7.
if(NB_TARGET_ARCH MATCHES "^(x86_64|AMD64|amd64|x64)$")
	set(NB_X86_64 ON)
else()
	set(NB_X86_64 OFF)
endif()

# A universal or multi-arch build would compile the lab sources for every slice,
# including the ones with no NEON. Refuse rather than fail deep in a header.
list(LENGTH NB_TARGET_ARCH _nb_arch_count)
if(_nb_arch_count GREATER 1)
	message(FATAL_ERROR
		"the conformance build targets one architecture at a time, got '${NB_TARGET_ARCH}'.\n"
		"  Configure once per architecture instead.")
endif()

message(STATUS "NAMBench conformance: target arch '${NB_TARGET_ARCH}', AArch64 = ${NB_AARCH64}, x86_64 = ${NB_X86_64}")

# ---------------------------------------------------------------------------
# Flags shared by every variant.
#
# Optimisation is forced on in all configurations, mirroring the rule
# project.yml states for the Xcode build: a Debug build must still exercise
# optimised engine code. For conformance the reason is different but no weaker
# — an unoptimised build does not exercise the vectoriser, and the vectoriser is
# where a portability bug would live.
# ---------------------------------------------------------------------------
add_library(nb_conformance_flags INTERFACE)

if(MSVC)
	target_compile_options(nb_conformance_flags INTERFACE
		/O2 /EHsc /bigobj /utf-8 /W3
		# Eigen and nlohmann are noisy under MSVC's conformance warnings and
		# neither is ours to fix.
		/wd4267 /wd4244 /wd4305)
	target_compile_definitions(nb_conformance_flags INTERFACE
		NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
	target_compile_options(nb_conformance_flags INTERFACE
		-O3 -Wall -Wextra -Wno-unused-parameter)
endif()

# ---------------------------------------------------------------------------
# ARMv7: the architecture flags are a CORRECTNESS setting here, not tuning.
#
# Three facts, each measured on the toolchain rather than read off a manual:
#
#   1. GCC's default for arm-linux-gnueabihf is -march=armv7-a+fp -mfpu=auto,
#      which defines neither __ARM_NEON__ nor __ARM_FEATURE_FMA. Without this
#      block an armhf build of this repo has no NEON at all.
#   2. -mfpu=neon gives __ARM_NEON__ but NOT __ARM_FEATURE_FMA. Eigen keys
#      EIGEN_VECTORIZE_FMA off that macro (ConfigureVectorization.h), and then
#      NEON/PacketMath.h selects the non-fused vmlaq_f32 for every pmadd instead
#      of vfmaq_f32. That silently changes a2_fast's own C=8 arithmetic — the
#      reference the whole lab is measured against.
#   3. -mcpu=cortex-a17 implies armv7ve, so these binaries carry hardware
#      integer divide and will not run on a plain armv7-a part. That is correct
#      for the target the ARMv7 lab is built for; it is stated here so nobody
#      mistakes the result for a general armhf build.
#
# -ffp-contract=fast is GCC's default and is stated explicitly because a2_fast's
# C=3 branch depends on it: its bit-identity premise is that the compiler
# contracts a*b+c into a fused multiply-add. Kernels that must NOT contract block
# it locally (a32lab::compat::round_now), never by turning this off globally.
# ---------------------------------------------------------------------------
set(NAMBENCH_ARM_CPU "cortex-a17" CACHE STRING "-mcpu for ARMv7 targets")
set(NAMBENCH_ARM_FPU "neon-vfpv4" CACHE STRING "-mfpu for ARMv7 targets")

if(NB_ARMV7 AND NOT MSVC)
	target_compile_options(nb_conformance_flags INTERFACE
		-mcpu=${NAMBENCH_ARM_CPU}
		-mfpu=${NAMBENCH_ARM_FPU}
		-mfloat-abi=hard
		-ffp-contract=fast)
	# The cross toolchain's libstdc++/libgcc are usually newer than the ones on
	# the device. Static-linking just those two removes the most likely
	# "cannot load" failure without touching the engine libraries, whose
	# separation is the point of the layout.
	target_link_options(nb_conformance_flags INTERFACE
		-static-libstdc++ -static-libgcc)
	message(STATUS "NAMBench conformance: ARMv7 flags -mcpu=${NAMBENCH_ARM_CPU} "
		"-mfpu=${NAMBENCH_ARM_FPU} -mfloat-abi=hard")
endif()

# ---------------------------------------------------------------------------
# x86_64: AVX2 + FMA are a CORRECTNESS setting here, not tuning.
#
# GCC's default -march=x86-64 is SSE2. Eigen then uses 4-wide packets and does
# not define EIGEN_VECTORIZE_FMA, so a2_fast's C=8 path would compute different
# bits from the AVX2 kernels — and from what a plugin on this CPU would ship.
# -mavx2 -mfma selects Eigen's AVX packet of 8 and fused multiply-add.
# -ffp-contract=fast is stated because a2_fast's C=3 branch depends on the
# compiler contracting a*b+c into an FMA.
# ---------------------------------------------------------------------------
if(NB_X86_64 AND NOT MSVC)
	target_compile_options(nb_conformance_flags INTERFACE
		-mavx2 -mfma -ffp-contract=fast)
	message(STATUS "NAMBench conformance: x86_64 flags -mavx2 -mfma -ffp-contract=fast")
elseif(NB_X86_64 AND MSVC)
	target_compile_options(nb_conformance_flags INTERFACE /arch:AVX2)
	message(STATUS "NAMBench conformance: x86_64 flags /arch:AVX2")
endif()

target_compile_definitions(nb_conformance_flags INTERFACE
	NDEBUG=1
	NAM_ENABLE_A2_FAST=1)

# The premise the A32 lab asserts in its compat header, checked once here so the
# failure names the flag rather than arriving as a parity mismatch 40 minutes
# into a sweep.
if(NB_ARMV7 AND NOT MSVC)
	include(CheckCXXSourceCompiles)
	set(CMAKE_REQUIRED_FLAGS
		"-mcpu=${NAMBENCH_ARM_CPU} -mfpu=${NAMBENCH_ARM_FPU} -mfloat-abi=hard")
	check_cxx_source_compiles("
		#if !defined(__ARM_NEON) || !defined(__ARM_FEATURE_FMA)
		#error no neon-vfpv4
		#endif
		int main() { return 0; }"
		NB_ARMV7_HAS_NEON_FMA)
	unset(CMAKE_REQUIRED_FLAGS)
	if(NOT NB_ARMV7_HAS_NEON_FMA)
		message(FATAL_ERROR
			"this ARMv7 toolchain does not provide NEON with VFPv4 fused multiply-add.\n"
			"  -mcpu=${NAMBENCH_ARM_CPU} -mfpu=${NAMBENCH_ARM_FPU} defined neither\n"
			"  __ARM_NEON nor __ARM_FEATURE_FMA. Without FMA, Eigen computes a2_fast's\n"
			"  C=8 path with non-fused vmlaq_f32, which is a different arithmetic to be\n"
			"  bit-identical to. Set NAMBENCH_ARM_FPU to an fpu that has it.")
	endif()
endif()

# ---------------------------------------------------------------------------
# One function builds all four variants, so the only things that can differ
# between them are the arguments — which is the same discipline the Engine
# target template enforces in project.yml.
#
#   nb_add_variant(<target> VENDOR <upstream|planar> PREFIX <sym> NAME <display>
#                  [DEFINES ...] [SOURCES ...])
# ---------------------------------------------------------------------------
function(nb_add_variant target)
	cmake_parse_arguments(V "" "VENDOR;PREFIX;NAME" "DEFINES;SOURCES" ${ARGN})

	set(_tree "${NB_VENDOR}/${V_VENDOR}")

	file(GLOB _nam_sources CONFIGURE_DEPENDS
		"${_tree}/NAM/*.cpp"
		"${_tree}/NAM/*/*.cpp")

	add_executable(${target}
		"${NB_ROOT}/Tools/nam_conformance.cpp"
		"${NB_ROOT}/Sources/Shim/nam_bench_shim.cpp"
		${V_SOURCES}
		${_nam_sources})

	target_include_directories(${target} PRIVATE
		"${_tree}"
		"${NB_ROOT}/Sources/Shim"
		"${NB_ROOT}/Sources/SlimEngines"
		"${NB_ROOT}/Sources/FullEngines"
		"${NB_ROOT}/Sources/A32Engines"
		"${NB_ROOT}/Sources/X64Engines")

	# Eigen and nlohmann as SYSTEM, so -Wall -Wextra stays about our code.
	target_include_directories(${target} SYSTEM PRIVATE
		"${_tree}/Dependencies/nlohmann"
		"${NB_VENDOR}/eigen")

	# NB_VARIANT_NAME is passed unquoted and stringized inside the shim, exactly
	# as project.yml does it, so both builds agree on the reported name.
	target_compile_definitions(${target} PRIVATE
		NB_PREFIX=${V_PREFIX}
		NB_VARIANT_NAME=${V_NAME}
		${V_DEFINES})

	target_link_libraries(${target} PRIVATE nb_conformance_flags)

	set_target_properties(${target} PROPERTIES
		CXX_VISIBILITY_PRESET hidden
		VISIBILITY_INLINES_HIDDEN ON)

	# std::filesystem needs an explicit library on the GCC versions that still
	# ship it separately.
	if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
		target_link_libraries(${target} PRIVATE stdc++fs)
	endif()
endfunction()

# ---------------------------------------------------------------------------
# Which variants to build.
#
# `upstream` and `planar` are the live comparison — the reference against the
# kernels proposed in Core PR #313 — and are always built. Everything else is
# regression insurance on code that no longer changes, and it is not cheap:
# measured on an M2, all six conformance targets take 256 s against 32 s for
# these two alone. Most of that is the kernel labs compiling 67 NEON candidates
# at -O3, which is also what makes a CI job sit silent at 95% long enough to
# look hung.
#
# NAMBENCH_ALL_VARIANTS brings back both kernel labs. What it buys:
#
#   labs      bit-identity checks on the verbatim ports, which are what make
#             every other lab number mean anything.
#
# Not worthless, but a check on static code. It belongs on a deliberate run
# rather than on every push.
# ---------------------------------------------------------------------------
option(NAMBENCH_ALL_VARIANTS
	"Also build the kernel labs" OFF)

# --- Variant 1: sdatkinson/NeuralAmpModelerCore, routed to a2_fast ----------
nb_add_variant(nam_conformance_upstream
	VENDOR upstream
	PREFIX nb_upstream
	NAME a2_fast)

# ---------------------------------------------------------------------------
# The planar NEON kernels, as proposed to Core in PR #313.
#
# The checkout is the head of that draft PR, so the thing measured here and the
# thing proposed there cannot drift apart.
#
# NAM_A2_PLANAR — the switch that decides whether the kernels exist at all — is
# defined inside a2_planar.h for any target that defines __aarch64__, for
# 32-bit ARM that also defines __ARM_NEON and __ARM_FEATURE_FMA, and for x86_64
# with AVX2 and FMA. The ARMv7 arm of that gate is why the -mfpu block above is
# a correctness setting: at -mfpu=neon the gate stays shut, and this variant
# silently becomes a2_fast. The AVX2 arm needs -mavx2 -mfma for the same reason.
# Elsewhere the translation unit compiles to an object with no symbols and this
# variant is plain a2_fast. That is not a build failure and must not be treated
# as one: the driver asks which engine it actually got, and reports a2_fast
# honestly.
#
# Nothing needs forcing. The gate used to be __APPLE__ && __aarch64__, and this
# file used to carry a NAMBENCH_FORCE_A2_PLANAR option to open it; the gate has
# since been widened upstream three times — to AArch64, then to ARMv7, then to
# AVX2+FMA — each time on the evidence that option was added to collect, so
# both are gone.
# ---------------------------------------------------------------------------
nb_add_variant(nam_conformance_planar
	VENDOR planar
	PREFIX nb_planar
	NAME a2_planar
	DEFINES NB_VENDOR_HAS_PLANAR=1)

# The labs need more than AArch64. They are written for the Clang/GCC dialect —
# `#pragma clang loop`, `#pragma clang fp contract`, __builtin_prefetch — which
# MSVC proper does not speak. That is not a portability defect to fix: those
# pragmas are how a candidate kernel pins down the codegen it is testing, and a
# version with them stripped out would be a different kernel. clang-cl is fine
# and is not excluded here, because it understands all of it.
if(NAMBENCH_ALL_VARIANTS AND NB_AARCH64 AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
	set(NB_BUILD_LABS ON)
else()
	set(NB_BUILD_LABS OFF)
endif()

# The A32 lab builds on AArch64 as well as on ARMv7, and that is deliberate.
# Its compat header forwards every shim to the native instruction on AArch64, so
# building it here costs nothing and gives a free bit-identity check on the
# build host before anything is copied to the board. Only its *timings* are
# ARMv7-only — on AArch64 they would just be a worse-tiled slim lab, which is why
# the benchmark driver takes the lab from the ARMv7 build.
if(NAMBENCH_ALL_VARIANTS AND (NB_ARMV7 OR NB_AARCH64) AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
	set(NB_BUILD_LABS_A32 ON)
else()
	set(NB_BUILD_LABS_A32 OFF)
endif()

# The x86_64 AVX2 lab — only meaningful on x86_64 with AVX2+FMA.
if(NAMBENCH_ALL_VARIANTS AND NB_X86_64 AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
	set(NB_BUILD_LABS_X64 ON)
else()
	set(NB_BUILD_LABS_X64 OFF)
endif()

message(STATUS "NAMBench conformance: all variants = ${NAMBENCH_ALL_VARIANTS}, kernel labs = ${NB_BUILD_LABS}, a32 lab = ${NB_BUILD_LABS_A32}, x64 lab = ${NB_BUILD_LABS_X64}")

if(NB_BUILD_LABS_A32)
	file(GLOB _a32_sources CONFIGURE_DEPENDS "${NB_ROOT}/Sources/A32Engines/*.cpp")

	# --- Variant 5: the 32-bit ARM lab, both submodels ---------------------
	#
	# From vendor/upstream, like the slim lab: a2_fast is this lab's only
	# reference at both channel counts.
	nb_add_variant(nam_conformance_a32
		VENDOR upstream
		PREFIX nb_a32
		NAME a32
		DEFINES NB_ENABLE_A32_LAB=1
		SOURCES ${_a32_sources})
endif()

if(NB_BUILD_LABS_X64)
	file(GLOB _x64_sources CONFIGURE_DEPENDS "${NB_ROOT}/Sources/X64Engines/*.cpp")

	# --- Variant 6: the x86_64 AVX2 lab, both submodels --------------------
	nb_add_variant(nam_conformance_x64
		VENDOR upstream
		PREFIX nb_x64
		NAME x64
		DEFINES NB_ENABLE_X64_LAB=1
		SOURCES ${_x64_sources})
endif()

if(NB_BUILD_LABS)
	file(GLOB _slim_sources CONFIGURE_DEPENDS "${NB_ROOT}/Sources/SlimEngines/*.cpp")
	file(GLOB _full_sources CONFIGURE_DEPENDS "${NB_ROOT}/Sources/FullEngines/*.cpp")

	# --- Variant 3: the slimmed-path lab, 3-channel submodel ---------------
	nb_add_variant(nam_conformance_slim
		VENDOR upstream
		PREFIX nb_slim
		NAME slim
		DEFINES NB_ENABLE_SLIM_LAB=1
		SOURCES ${_slim_sources})

	# --- Variant 4: the full-path lab, 8-channel submodel ------------------
	nb_add_variant(nam_conformance_full
		VENDOR upstream
		PREFIX nb_full
		NAME full
		DEFINES NB_ENABLE_FULL_LAB=1
		SOURCES ${_full_sources})
endif()

# ---------------------------------------------------------------------------
# The benchmark, optional and off by default.
#
# Everything above answers "is it correct here". This answers "how fast is it
# here", and it exists for one reason: the numbers this project publishes come
# from the Xcode build, and the Xcode build does not run on a Raspberry Pi.
#
# It is built differently from the conformance targets, and has to be. A
# benchmark comparing two engines must run them in ONE process — the app and the
# CLI do, and measuring across two processes would put the allocator, the page
# cache and the scheduler between the two numbers. So this reproduces the Xcode
# layout rather than the conformance layout: one shared library per variant,
# each hiding its own nam:: symbols behind -fvisibility=hidden and exporting only
# its prefixed C API, all four loaded into one driver.
#
# Not available under MSVC. That layout depends on hidden visibility plus a
# default-visibility attribute on the exports, which is not how Windows DLLs
# work — they need __declspec(dllexport) and an explicit import library. Windows
# gets conformance, which is what it is for.
# ---------------------------------------------------------------------------
option(NAMBENCH_BUILD_BENCHMARK "Build the portable benchmark driver" OFF)

# The Rust engine, built by Cargo into the same driver. Opt-in rather than
# automatic: it needs a Rust toolchain (1.99 or newer, the crate's MSRV) and
# vendor/nam-rs, and the conformance build and CI must not depend on either.
option(NAMBENCH_BUILD_RS "Build the NeuralAmpModeler-rs variant (needs Rust 1.99+)" OFF)

if(NAMBENCH_BUILD_BENCHMARK AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
	message(FATAL_ERROR
		"NAMBENCH_BUILD_BENCHMARK needs hidden-visibility shared libraries, which "
		"MSVC does not provide. Use the conformance targets on Windows.")
endif()

if(NAMBENCH_BUILD_BENCHMARK)
	# Same arguments as nb_add_variant, but produces a shared library carrying
	# only the shim's prefixed C API.
	function(nb_add_engine_library target)
		cmake_parse_arguments(V "" "VENDOR;PREFIX;NAME" "DEFINES;SOURCES" ${ARGN})

		set(_tree "${NB_VENDOR}/${V_VENDOR}")
		file(GLOB _nam_sources CONFIGURE_DEPENDS
			"${_tree}/NAM/*.cpp"
			"${_tree}/NAM/*/*.cpp")

		add_library(${target} SHARED
			"${NB_ROOT}/Sources/Shim/nam_bench_shim.cpp"
			${V_SOURCES}
			${_nam_sources})

		target_include_directories(${target} PRIVATE
			"${_tree}"
			"${NB_ROOT}/Sources/Shim"
			"${NB_ROOT}/Sources/SlimEngines"
			"${NB_ROOT}/Sources/FullEngines"
			"${NB_ROOT}/Sources/A32Engines"
			"${NB_ROOT}/Sources/X64Engines")

		target_include_directories(${target} SYSTEM PRIVATE
			"${_tree}/Dependencies/nlohmann"
			"${NB_VENDOR}/eigen")

		target_compile_definitions(${target} PRIVATE
			NB_PREFIX=${V_PREFIX}
			NB_VARIANT_NAME=${V_NAME}
			${V_DEFINES})

		target_link_libraries(${target} PRIVATE nb_conformance_flags)

		# The whole arrangement rests on this: without hidden visibility both
		# checkouts would export nam:: and the dynamic linker would bind one
		# library's calls to the other's code, silently measuring the same engine
		# twice.
		set_target_properties(${target} PROPERTIES
			CXX_VISIBILITY_PRESET hidden
			VISIBILITY_INLINES_HIDDEN ON)
	endfunction()

	nb_add_engine_library(nam_engine_upstream
		VENDOR upstream PREFIX nb_upstream NAME a2_fast)

	nb_add_engine_library(nam_engine_planar
		VENDOR planar PREFIX nb_planar NAME a2_planar
		DEFINES NB_VENDOR_HAS_PLANAR=1)

	set(NB_ENGINE_LIBRARIES nam_engine_upstream nam_engine_planar)

	# The tone-3000/embedded Cortex-A76 engines. AArch64 Linux only, and not
	# because of the C language: the generated kernels' tile shapes and
	# instruction schedule are tuned for the A76, `-mcpu=cortex-a76` is part of
	# what is being measured, and Apple's clang has no `-mcpu` for arm64. The
	# engine is also not a lab — it exposes the base API and serves both A2
	# submodels through two generated translation units.
	#
	# The translation units are C, built with the flags its own README
	# specifies, rather than through nb_conformance_flags: that carries the C++
	# dialect and does not add -ffast-math, which the generated code's accuracy
	# and scheduling assume.
	if(NB_AARCH64 AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT MSVC)
		set(NB_BUILD_T3K ON)
	else()
		set(NB_BUILD_T3K OFF)
	endif()

	if(NB_BUILD_T3K)
		set(NB_T3K_ENGINE "${NB_VENDOR}/t3k-embedded/engines/cortex-a76")
		foreach(_t3k_required
			"${NB_T3K_ENGINE}/a2lite/nam_a2lite.c"
			"${NB_T3K_ENGINE}/a2lite/nam_a2lite.h"
			"${NB_T3K_ENGINE}/a2full/nam_a2full.c"
			"${NB_T3K_ENGINE}/a2full/nam_a2full.h")
			if(NOT EXISTS "${_t3k_required}")
				message(FATAL_ERROR
					"missing ${_t3k_required}\n"
					"  vendor/ is fetched at pinned commits and is not committed. Run:\n"
					"      ./Scripts/fetch-vendor.sh")
			endif()
		endforeach()

		# The driver's protocol is 64-frame blocks, so that is the block hint and
		# the maximum buffer. kMaxBufferSize in t3k_common.h restates the limit
		# and the wrapper refuses a larger block rather than letting the engine
		# write past its ring buffers.
		add_library(nam_engine_t3k_objects OBJECT
			"${NB_T3K_ENGINE}/a2lite/nam_a2lite.c"
			"${NB_T3K_ENGINE}/a2full/nam_a2full.c")

		set_target_properties(nam_engine_t3k_objects PROPERTIES
			POSITION_INDEPENDENT_CODE ON
			C_VISIBILITY_PRESET hidden)

		target_compile_options(nam_engine_t3k_objects PRIVATE
			-O3 -ffast-math -mcpu=cortex-a76
			-DNAM_A2LITE_BLOCK_HINT=64
			-DNAM_A2FULL_BLOCK_HINT=64
			-DNAM_A2LITE_MAX_BUFFER_SIZE=64
			-DNAM_A2FULL_MAX_BUFFER_SIZE=64)

		nb_add_engine_library(nam_engine_t3k
			VENDOR upstream PREFIX nb_t3k NAME t3k_embedded
			DEFINES NB_ENABLE_T3K=1
			SOURCES
				"${NB_ROOT}/Sources/EmbeddedEngines/t3k_common.cpp"
				$<TARGET_OBJECTS:nam_engine_t3k_objects>)

		target_include_directories(nam_engine_t3k PRIVATE
			"${NB_ROOT}/Sources/EmbeddedEngines"
			"${NB_T3K_ENGINE}/a2lite"
			"${NB_T3K_ENGINE}/a2full")

		list(APPEND NB_ENGINE_LIBRARIES nam_engine_t3k)
	endif()

	# hayai's a3rt runtime (A3Net graphs: A2 and the A3 candidates), opt-in by pointing
	# NAMBENCH_A3RT_DIR at hayai's runtime/ directory. It is not a Core tree, so it is built
	# as its own hidden-visibility library rather than through nb_add_engine_library. Flags
	# are a3rt's own (-O3 -ffp-contract=fast, no -ffast-math), as its README specifies.
	set(NAMBENCH_A3RT_DIR "" CACHE PATH "hayai runtime/ directory; enables the a3rt engine")
	if(NAMBENCH_A3RT_DIR)
		add_library(nam_engine_a3rt SHARED
			"${NB_ROOT}/Sources/A3Engines/a3rt_shim.cpp"
			"${NAMBENCH_A3RT_DIR}/src/engine.cpp"
			"${NAMBENCH_A3RT_DIR}/src/model_json.cpp")
		target_include_directories(nam_engine_a3rt PRIVATE
			"${NB_ROOT}/Sources/Shim" "${NAMBENCH_A3RT_DIR}/include")
		target_compile_options(nam_engine_a3rt PRIVATE -O3 -ffp-contract=fast -Wall -Wextra)
		set_target_properties(nam_engine_a3rt PROPERTIES
			CXX_VISIBILITY_PRESET hidden
			VISIBILITY_INLINES_HIDDEN ON)
		list(APPEND NB_ENGINE_LIBRARIES nam_engine_a3rt)
	endif()

	if(NB_BUILD_LABS)
		nb_add_engine_library(nam_engine_slim
			VENDOR upstream PREFIX nb_slim NAME slim
			DEFINES NB_ENABLE_SLIM_LAB=1
			SOURCES ${_slim_sources})

		nb_add_engine_library(nam_engine_full
			VENDOR upstream PREFIX nb_full NAME full
			DEFINES NB_ENABLE_FULL_LAB=1
			SOURCES ${_full_sources})

		list(APPEND NB_ENGINE_LIBRARIES nam_engine_slim nam_engine_full)
	endif()

	# The a32 lab is only worth *measuring* on ARMv7 — on AArch64 its compat
	# shims forward to the native instructions, so its timings would just be a
	# worse-tiled slim lab. It is still built for conformance on both (above);
	# this is the benchmark half, and it is ARMv7-only on purpose.
	if(NB_BUILD_LABS_A32 AND NB_ARMV7)
		nb_add_engine_library(nam_engine_a32
			VENDOR upstream PREFIX nb_a32 NAME a32
			DEFINES NB_ENABLE_A32_LAB=1
			SOURCES ${_a32_sources})

		list(APPEND NB_ENGINE_LIBRARIES nam_engine_a32)
	endif()

	if(NB_BUILD_LABS_X64)
		nb_add_engine_library(nam_engine_x64
			VENDOR upstream PREFIX nb_x64 NAME x64
			DEFINES NB_ENABLE_X64_LAB=1
			SOURCES ${_x64_sources})

		list(APPEND NB_ENGINE_LIBRARIES nam_engine_x64)
	endif()

	# nb_counters.cpp is part of the driver, not of any engine: it must not be
	# linked into a shared engine library, where its perf_event_open would end up
	# inside the thing being measured.
	add_executable(nam_benchmark
		"${NB_ROOT}/Tools/nam_benchmark.cpp"
		"${NB_ROOT}/Tools/nb_counters.cpp")

	target_include_directories(nam_benchmark PRIVATE "${NB_ROOT}/Sources/Shim")
	target_link_libraries(nam_benchmark PRIVATE nb_conformance_flags ${NB_ENGINE_LIBRARIES})

	if(NB_BUILD_LABS)
		target_compile_definitions(nam_benchmark PRIVATE NAMBENCH_HAVE_LABS=1)
	endif()
	if(NB_BUILD_LABS_A32 AND NB_ARMV7)
		target_compile_definitions(nam_benchmark PRIVATE NAMBENCH_HAVE_A32_LAB=1)
	endif()
	if(NB_BUILD_LABS_X64)
		target_compile_definitions(nam_benchmark PRIVATE NAMBENCH_HAVE_X64_LAB=1)
	endif()
	if(NB_BUILD_T3K)
		target_compile_definitions(nam_benchmark PRIVATE NAMBENCH_HAVE_T3K=1)
	endif()

	# -----------------------------------------------------------------------
	# NeuralAmpModeler-rs.
	#
	# Built by Cargo from Sources/RsEngines, against the crate fetched into
	# vendor/nam-rs, and linked into the same driver as a cdylib exporting the
	# same nb_rs_* C API the C++ shims export under their own prefixes. That is
	# what puts it in the same process, under the same protocol, as everything
	# else rather than in a second run that would have to be compared across
	# processes.
	#
	# The library is copied next to the executable because the build tree is
	# copied to the machine under test as a unit on aarch64: the board that
	# measures it cannot compile it.
	# -----------------------------------------------------------------------
	if(NAMBENCH_BUILD_RS)
		find_program(NB_CARGO_EXECUTABLE cargo)
		if(NOT NB_CARGO_EXECUTABLE)
			message(FATAL_ERROR
				"NAMBENCH_BUILD_RS needs cargo (Rust 1.99+) on PATH. Install it with "
				"rustup, or configure without -DNAMBENCH_BUILD_RS=ON.")
		endif()
		if(NOT EXISTS "${NB_ROOT}/vendor/nam-rs/Cargo.toml")
			message(FATAL_ERROR
				"vendor/nam-rs is missing. Run Scripts/fetch-vendor.sh first.")
		endif()

		set(NB_RS_DIR "${NB_ROOT}/Sources/RsEngines")
		set(NB_RS_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/rs")
		set(NB_RS_LIB_NAME "${CMAKE_SHARED_LIBRARY_PREFIX}nam_rs_shim${CMAKE_SHARED_LIBRARY_SUFFIX}")
		set(NB_RS_LIB "${NB_RS_TARGET_DIR}/release/${NB_RS_LIB_NAME}")

		add_custom_command(
			OUTPUT "${NB_RS_LIB}"
			COMMAND ${CMAKE_COMMAND} -E env
				"CARGO_TARGET_DIR=${NB_RS_TARGET_DIR}"
				"${NB_CARGO_EXECUTABLE}" build --release --manifest-path "${NB_RS_DIR}/Cargo.toml"
			# Cargo reads .cargo/config.toml from the *current directory* and its
			# ancestors, not from the manifest's directory. Without this the
			# crate's x86-64-v3 requirement and the cdylib's install name are
			# both silently skipped — the first fails the build on x86_64, the
			# second only shows up when the tree is copied to another machine.
			WORKING_DIRECTORY "${NB_RS_DIR}"
			DEPENDS
				"${NB_RS_DIR}/src/lib.rs"
				"${NB_RS_DIR}/Cargo.toml"
				"${NB_RS_DIR}/Cargo.lock"
				"${NB_RS_DIR}/.cargo/config.toml"
				"${NB_ROOT}/vendor/nam-rs/Cargo.toml"
				"${NB_ROOT}/vendor/nam-rs/src/lib.rs"
			COMMENT "Building the NeuralAmpModeler-rs shim (cargo)"
			VERBATIM)

		add_custom_target(nam_rs_shim DEPENDS "${NB_RS_LIB}")
		add_dependencies(nam_benchmark nam_rs_shim)
		target_link_libraries(nam_benchmark PRIVATE "${NB_RS_LIB}")
		target_compile_definitions(nam_benchmark PRIVATE NAMBENCH_HAVE_RS=1)

		add_custom_command(TARGET nam_benchmark POST_BUILD
			COMMAND ${CMAKE_COMMAND} -E copy_if_different
				"${NB_RS_LIB}" "$<TARGET_FILE_DIR:nam_benchmark>/${NB_RS_LIB_NAME}"
			VERBATIM)
	endif()

	# Find the engine libraries next to the executable, so the build tree can be
	# copied to the machine under test as a unit.
	if(APPLE)
		set_target_properties(nam_benchmark PROPERTIES
			BUILD_RPATH "@loader_path"
			INSTALL_RPATH "@loader_path")
	else()
		set_target_properties(nam_benchmark PROPERTIES
			BUILD_RPATH "$ORIGIN"
			INSTALL_RPATH "$ORIGIN")
	endif()

	# -----------------------------------------------------------------------
	# The multi-model benchmark.
	#
	# Same engine libraries, same shims, same protocol primitives as
	# nam_benchmark; what differs is what a pass is: k cores each rendering n
	# instances at the block deadline, plus the warm-neighbour and activation
	# experiments. It measures whole engines only, so it carries no lab
	# definitions.
	add_executable(nam_multimodel
		"${NB_ROOT}/Tools/nam_multimodel.cpp"
		"${NB_ROOT}/Tools/nb_counters.cpp")

	target_include_directories(nam_multimodel PRIVATE "${NB_ROOT}/Sources/Shim")
	target_link_libraries(nam_multimodel PRIVATE nb_conformance_flags ${NB_ENGINE_LIBRARIES})
	if(NB_BUILD_T3K)
		target_compile_definitions(nam_multimodel PRIVATE NAMBENCH_HAVE_T3K=1)
	endif()
	if(NAMBENCH_A3RT_DIR)
		target_compile_definitions(nam_multimodel PRIVATE NAMBENCH_HAVE_A3RT=1)
	endif()

	if(NAMBENCH_BUILD_RS)
		add_dependencies(nam_multimodel nam_rs_shim)
		target_link_libraries(nam_multimodel PRIVATE "${NB_RS_LIB}")
		target_compile_definitions(nam_multimodel PRIVATE NAMBENCH_HAVE_RS=1)
		add_custom_command(TARGET nam_multimodel POST_BUILD
			COMMAND ${CMAKE_COMMAND} -E copy_if_different
				"${NB_RS_LIB}" "$<TARGET_FILE_DIR:nam_multimodel>/${NB_RS_LIB_NAME}"
			VERBATIM)
	endif()

	if(APPLE)
		set_target_properties(nam_multimodel PROPERTIES
			BUILD_RPATH "@loader_path"
			INSTALL_RPATH "@loader_path")
	else()
		set_target_properties(nam_multimodel PROPERTIES
			BUILD_RPATH "$ORIGIN"
			INSTALL_RPATH "$ORIGIN")
	endif()

	# -----------------------------------------------------------------------
	# The impulse-response benchmark.
	#
	# Same shape as the engine libraries above and for the same reason: two
	# NeuralAmpModelerCore trees both define nam::Linear, so measuring them in
	# one process needs one hidden-visibility shared library each, exporting
	# nothing but its prefixed C API.
	#
	# `linear` is upstream Core's Linear; `linearplus` is the same commit with
	# the FFT path replaced. Both build against vendor/eigen, like every other
	# Core tree, which is the part that matters: the convolution is Eigen code.
	#
	# `adt_upstream`, AudioDSPTools' direct FIR, is what the plugin's IR slot
	# runs today, and is measured only when asked for. It builds against
	# vendor/eigen-adt rather than vendor/eigen, because AudioDSPTools pins a
	# different Eigen than Core does (see Scripts/fetch-vendor.sh).
	# -----------------------------------------------------------------------
	function(nb_add_linear_library target)
		cmake_parse_arguments(V "" "VENDOR;PREFIX;NAME" "DEFINES" ${ARGN})

		set(_tree "${NB_VENDOR}/${V_VENDOR}")
		# The whole tree rather than linear.cpp alone, so that a variant which
		# moves its convolution into a file of its own still builds.
		file(GLOB _nam_sources CONFIGURE_DEPENDS
			"${_tree}/NAM/*.cpp"
			"${_tree}/NAM/*/*.cpp")

		add_library(${target} SHARED
			"${NB_ROOT}/Sources/Shim/nam_ir_linear_shim.cpp"
			${_nam_sources})

		target_include_directories(${target} PRIVATE
			"${_tree}"
			"${NB_ROOT}/Sources/Shim")

		target_include_directories(${target} SYSTEM PRIVATE
			"${_tree}/Dependencies/nlohmann"
			"${NB_VENDOR}/eigen")

		target_compile_definitions(${target} PRIVATE
			NB_IR_PREFIX=${V_PREFIX}
			NB_IR_VARIANT_NAME=${V_NAME}
			${V_DEFINES})

		target_link_libraries(${target} PRIVATE nb_conformance_flags)

		set_target_properties(${target} PROPERTIES
			CXX_VISIBILITY_PRESET hidden
			VISIBILITY_INLINES_HIDDEN ON)
	endfunction()

	nb_add_linear_library(nam_ir_linear
		VENDOR upstream PREFIX nb_ir_linear NAME linear)

	nb_add_linear_library(nam_ir_linearplus
		VENDOR linearplus PREFIX nb_ir_linearplus NAME linearplus)

	if(IS_DIRECTORY "${NB_VENDOR}/eigen-adt")
		set(NB_ADT_EIGEN "${NB_VENDOR}/eigen-adt")
	else()
		set(NB_ADT_EIGEN "${NB_VENDOR}/eigen")
	endif()

	function(nb_add_adt_library target)
		cmake_parse_arguments(V "" "VENDOR;PREFIX;NAME" "DEFINES" ${ARGN})

		set(_tree "${NB_VENDOR}/${V_VENDOR}")
		# Only what ImpulseResponse needs. NoiseGate and RecursiveLinearFilter
		# are the rest of the plugin's chain and are not under test here.
		add_library(${target} SHARED
			"${NB_ROOT}/Sources/Shim/nam_ir_adt_shim.cpp"
			"${_tree}/dsp/ImpulseResponse.cpp"
			"${_tree}/dsp/dsp.cpp"
			"${_tree}/dsp/wav.cpp")

		target_include_directories(${target} PRIVATE
			"${_tree}"
			"${NB_ROOT}/Sources/Shim")

		target_include_directories(${target} SYSTEM PRIVATE "${NB_ADT_EIGEN}")

		target_compile_definitions(${target} PRIVATE
			NB_IR_PREFIX=${V_PREFIX}
			NB_IR_VARIANT_NAME=${V_NAME}
			${V_DEFINES})

		target_link_libraries(${target} PRIVATE nb_conformance_flags)

		set_target_properties(${target} PROPERTIES
			CXX_VISIBILITY_PRESET hidden
			VISIBILITY_INLINES_HIDDEN ON)
	endfunction()

	nb_add_adt_library(nam_ir_adt_upstream
		VENDOR adt-upstream PREFIX nb_ir_adt_upstream NAME adt_upstream)

	add_executable(nam_ir_benchmark
		"${NB_ROOT}/Tools/nam_ir_benchmark.cpp"
		"${NB_ROOT}/Tools/nb_counters.cpp")

	target_include_directories(nam_ir_benchmark PRIVATE "${NB_ROOT}/Sources/Shim")
	target_link_libraries(nam_ir_benchmark PRIVATE
		nb_conformance_flags nam_ir_linear nam_ir_linearplus nam_ir_adt_upstream)

	if(APPLE)
		set_target_properties(nam_ir_benchmark PROPERTIES
			BUILD_RPATH "@loader_path"
			INSTALL_RPATH "@loader_path")
	else()
		set_target_properties(nam_ir_benchmark PROPERTIES
			BUILD_RPATH "$ORIGIN"
			INSTALL_RPATH "$ORIGIN")
	endif()
endif()

# ---------------------------------------------------------------------------
# The test.
#
# The model is upstream's own example_models/A2.nam, which fetch-vendor.sh
# brings in with the rest of the checkout. It is a genuine A2 SlimmableContainer
# — a 3-channel nano submodel at max_value 0.5 and an 8-channel full submodel at
# max_value 1.0, 23 layers each — so it exercises every path the benchmark does.
# Using it means CI needs no capture, which matters because the captures this
# repository benchmarks are other people's work and are not committed.
# ---------------------------------------------------------------------------
enable_testing()

set(NB_CONFORMANCE_MODEL "${NB_VENDOR}/upstream/example_models/A2.nam"
	CACHE FILEPATH "The .nam the conformance run loads")

find_package(Python3 COMPONENTS Interpreter)

set(NB_RUN_TARGETS nam_conformance_upstream nam_conformance_planar)
if(NB_BUILD_LABS)
	list(APPEND NB_RUN_TARGETS nam_conformance_slim nam_conformance_full)
endif()
if(NB_BUILD_LABS_A32)
	list(APPEND NB_RUN_TARGETS nam_conformance_a32)
endif()
if(NB_BUILD_LABS_X64)
	list(APPEND NB_RUN_TARGETS nam_conformance_x64)
endif()

foreach(_target ${NB_RUN_TARGETS})
	add_test(NAME run.${_target}
		COMMAND ${_target}
			--model "${NB_CONFORMANCE_MODEL}"
			--out "${CMAKE_CURRENT_BINARY_DIR}/conformance")
endforeach()

if(Python3_Interpreter_FOUND)
	add_test(NAME compare
		COMMAND "${Python3_EXECUTABLE}" "${NB_ROOT}/Scripts/compare-conformance.py"
			"${CMAKE_CURRENT_BINARY_DIR}/conformance")
	# Every variant must have written its records before anything is compared.
	set_tests_properties(compare PROPERTIES DEPENDS "${NB_RUN_TARGETS}")
	foreach(_target ${NB_RUN_TARGETS})
		set_tests_properties(run.${_target} PROPERTIES FIXTURES_SETUP conformance_data)
	endforeach()
	set_tests_properties(compare PROPERTIES FIXTURES_REQUIRED conformance_data)
else()
	message(WARNING "Python 3 not found; the parity comparison will not run")
endif()
