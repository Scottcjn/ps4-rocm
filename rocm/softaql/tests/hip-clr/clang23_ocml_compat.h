// HIP 6.4.4 headers call these three ocml functions, which clang 23's
// __clang_hip_libdevice_declares.h no longer declares. ocml.bc (device-libs) still defines them.
#pragma once
extern "C" __attribute__((device, const)) double __ocml_ceil_f64(double);
extern "C" __attribute__((device, const)) double __ocml_floor_f64(double);
extern "C" __attribute__((device, const)) double __ocml_rint_f64(double);
// clang 23 removed this predefined macro (deprecated since clang 20); gfx701 is always wave64.
#ifndef __AMDGCN_WAVEFRONT_SIZE
#define __AMDGCN_WAVEFRONT_SIZE 64
#endif
