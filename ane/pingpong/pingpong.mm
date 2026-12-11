// GPU <-> ANE "ping-pong" without the CPU in the loop, vs the CPU-mediated handoff FreeToken-style integration uses.
// Work per round: GPU writes the ANE's input (16 experts x R rows x 2816, fp16) into a Metal buffer, the ANE runs the
// fused expert FFN (program emitted by ANEForge, run through Apple's private e5rt runtime, as ANEForge does), the GPU
// reads the ANE's output. Buffers are shared: the ANE's ports are bound directly to the Metal buffers
// (e5rt_buffer_object_create_from_mtlbuffer), so no copies in either mode.
//   cpu  : GPU cb (produce) commit + wait  ->  ANE execute_sync  ->  GPU cb (consume) commit + wait.
//   event: ANE op bound to a dependent event = the GPU's MTLSharedEvent (an IOSurfaceSharedEvent subclass) and a
//          completion event = a second MTLSharedEvent. Per round: ANE submitted async first, then ONE GPU cb:
//          produce, signal(n), wait(ane, n), consume. The CPU only waits for the end of the round.
// Correctness: inputs alternate between two sources; every consumed output is compared to the cpu-mode result for that
// source. Usage: pingpong PROGRAM_DIR R ROUNDS
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>

typedef long long ec;
#define FN(name, ...) typedef ec (*name##_t)(__VA_ARGS__); static name##_t name;
FN(e5rt_e5_compiler_config_options_create, void **)
FN(e5rt_e5_compiler_config_options_set_cache_bundle_location, void *, const char *)
FN(e5rt_e5_compiler_create_with_config, void **, void *)
FN(e5rt_e5_compiler_options_create, void **)
FN(e5rt_e5_compiler_options_set_compute_device_types_mask, void *, uint64_t)
FN(e5rt_e5_compiler_options_set_segmenter, void *, const char *)
FN(e5rt_e5_compiler_compile, void *, const char *, void *, void **)
FN(e5rt_program_library_retain_program_function, void *, const char *, void **)
FN(e5rt_precompiled_compute_op_create_options_create_with_program_function, void **, void *)
FN(e5rt_precompiled_compute_op_create_options_set_operation_name, void *, const char *)
FN(e5rt_precompiled_compute_op_create_options_set_allocate_intermediate_buffers, void *, int)
FN(e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options, void **, void *)
FN(e5rt_execution_stream_operation_retain_input_port, void *, const char *, void **)
FN(e5rt_execution_stream_operation_retain_output_port, void *, const char *, void **)
FN(e5rt_execution_stream_operation_bind_completion_event, void *, void *)
FN(e5rt_execution_stream_operation_bind_dependent_events, void *, void **, uint64_t)
FN(e5rt_io_port_bind_buffer_object, void *, void *)
FN(e5rt_buffer_object_create_from_mtlbuffer, void **, id)
FN(e5rt_buffer_object_alloc, void **, uint64_t, uint32_t)
FN(e5rt_buffer_object_get_data_ptr, void *, void **)
FN(e5rt_execution_stream_create, void **)
FN(e5rt_execution_stream_encode_operation, void *, void *)
FN(e5rt_execution_stream_execute_sync, void *)
FN(e5rt_async_event_create_from_iosurface_shared_event, void **, const char *, id)
FN(e5rt_async_event_set_active_future_value, void *, uint64_t)
FN(e5rt_async_event_get_last_signaled_value, void *, uint64_t *)
typedef ec (*submit_async_t)(void *, id);
static submit_async_t e5rt_execution_stream_submit_async;

static void *fw;
#define LOAD(name) do { name = (name##_t)dlsym(fw, #name); if (!name) { fprintf(stderr, "missing %s\n", #name); exit(2); } } while (0)
typedef const char *(*lastmsg_t)(void);
static lastmsg_t e5rt_get_last_error_message;
#define CK(x) do { ec _e = (x); if (_e) { fprintf(stderr, "%s -> %lld: %s\n", #x, _e, e5rt_get_last_error_message ? e5rt_get_last_error_message() : "?"); exit(3); } } while (0)

static double now_ms(void) {
  static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
  return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6;
}

struct Op { void *op, *stream; };

static Op make_op(const char *dir, void *bx, void *by, void *dep, void *done) {
  char mil[2048], cache[2048]; snprintf(mil, sizeof mil, "%s/model.mil", dir); snprintf(cache, sizeof cache, "%s/cache", dir);
  void *cfg, *comp, *opts, *lib, *fn, *oo, *op, *pin, *pout, *st;
  CK(e5rt_e5_compiler_config_options_create(&cfg)); e5rt_e5_compiler_config_options_set_cache_bundle_location(cfg, cache);
  CK(e5rt_e5_compiler_create_with_config(&comp, cfg)); CK(e5rt_e5_compiler_options_create(&opts));
  e5rt_e5_compiler_options_set_compute_device_types_mask(opts, 4 /* ANE */); e5rt_e5_compiler_options_set_segmenter(opts, "graph");
  CK(e5rt_e5_compiler_compile(comp, mil, opts, &lib));
  CK(e5rt_program_library_retain_program_function(lib, "main", &fn));
  CK(e5rt_precompiled_compute_op_create_options_create_with_program_function(&oo, fn));
  e5rt_precompiled_compute_op_create_options_set_operation_name(oo, "main");
  e5rt_precompiled_compute_op_create_options_set_allocate_intermediate_buffers(oo, 1);
  CK(e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options(&op, oo));
  CK(e5rt_execution_stream_operation_retain_input_port(op, "t0", &pin));
  CK(e5rt_execution_stream_operation_retain_output_port(op, "t14", &pout));
  CK(e5rt_io_port_bind_buffer_object(pin, bx)); CK(e5rt_io_port_bind_buffer_object(pout, by));
  if (dep) { void *evs[1] = {dep}; CK(e5rt_execution_stream_operation_bind_dependent_events(op, evs, 1)); }
  if (done) CK(e5rt_execution_stream_operation_bind_completion_event(op, done));
  CK(e5rt_execution_stream_create(&st)); CK(e5rt_execution_stream_encode_operation(st, op));
  return {op, st};
}

static const char *SRC =
  "#include <metal_stdlib>\nusing namespace metal;\n"
  "kernel void produce(device const half *a [[buffer(0)]], device half *x [[buffer(1)]], uint i [[thread_position_in_grid]]) { x[i] = a[i]; }\n"
  "kernel void consume(device const half *y [[buffer(0)]], device half *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = y[i]; }\n";

static void wait_cb(id<MTLCommandBuffer> cb, const char *what) {
  double t0 = now_ms();
  while (cb.status < MTLCommandBufferStatusCompleted) {
    if (now_ms() - t0 > 5000) { fprintf(stderr, "TIMEOUT waiting for %s (status %ld)\n", what, (long)cb.status); exit(4); }
  }
  if (cb.status == MTLCommandBufferStatusError) { fprintf(stderr, "GPU error in %s: %s\n", what, cb.error.description.UTF8String); exit(5); }
}

static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char **argv) { @autoreleasepool {
  if (argc < 4) { fprintf(stderr, "usage: pingpong DIR R ROUNDS\n"); return 1; }
  const char *dir = argv[1]; int R = atoi(argv[2]), N = atoi(argv[3]);
  const size_t n = (size_t)16 * R * 2816, bytes = n * 2;
  fw = dlopen("/System/Library/PrivateFrameworks/Espresso.framework/Espresso", RTLD_NOW);
  e5rt_get_last_error_message = (lastmsg_t)dlsym(fw, "e5rt_get_last_error_message");
  LOAD(e5rt_e5_compiler_config_options_create); LOAD(e5rt_e5_compiler_config_options_set_cache_bundle_location);
  LOAD(e5rt_e5_compiler_create_with_config); LOAD(e5rt_e5_compiler_options_create);
  LOAD(e5rt_e5_compiler_options_set_compute_device_types_mask); LOAD(e5rt_e5_compiler_options_set_segmenter);
  LOAD(e5rt_e5_compiler_compile); LOAD(e5rt_program_library_retain_program_function);
  LOAD(e5rt_precompiled_compute_op_create_options_create_with_program_function);
  LOAD(e5rt_precompiled_compute_op_create_options_set_operation_name);
  LOAD(e5rt_precompiled_compute_op_create_options_set_allocate_intermediate_buffers);
  LOAD(e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options);
  LOAD(e5rt_execution_stream_operation_retain_input_port); LOAD(e5rt_execution_stream_operation_retain_output_port);
  LOAD(e5rt_execution_stream_operation_bind_completion_event); LOAD(e5rt_execution_stream_operation_bind_dependent_events);
  LOAD(e5rt_io_port_bind_buffer_object); LOAD(e5rt_buffer_object_create_from_mtlbuffer);
  LOAD(e5rt_buffer_object_alloc); LOAD(e5rt_buffer_object_get_data_ptr);
  LOAD(e5rt_execution_stream_create); LOAD(e5rt_execution_stream_encode_operation); LOAD(e5rt_execution_stream_execute_sync);
  LOAD(e5rt_async_event_create_from_iosurface_shared_event); LOAD(e5rt_async_event_set_active_future_value);
  LOAD(e5rt_async_event_get_last_signaled_value);
  e5rt_execution_stream_submit_async = (submit_async_t)dlsym(fw, "e5rt_execution_stream_submit_async");
  if (!e5rt_execution_stream_submit_async) { fprintf(stderr, "missing submit_async\n"); return 2; }

  id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [dev newCommandQueue];
  NSError *err = nil; id<MTLLibrary> ml = [dev newLibraryWithSource:@(SRC) options:nil error:&err];
  if (!ml) { fprintf(stderr, "metal: %s\n", err.description.UTF8String); return 1; }
  id<MTLComputePipelineState> pp = [dev newComputePipelineStateWithFunction:[ml newFunctionWithName:@"produce"] error:&err];
  id<MTLComputePipelineState> pc = [dev newComputePipelineStateWithFunction:[ml newFunctionWithName:@"consume"] error:&err];
  // ANE port buffers: e5rt host buffers (type 0, the only kind the ANE op accepts), wrapped as Metal buffers
  // without a copy, so the GPU writes the ANE's input and reads its output in place.
  const size_t pg = 16384, pbytes = (bytes + pg - 1) / pg * pg;
  void *bx, *by, *px, *py;
  CK(e5rt_buffer_object_alloc(&bx, pbytes, 0)); CK(e5rt_buffer_object_get_data_ptr(bx, &px));
  CK(e5rt_buffer_object_alloc(&by, pbytes, 0)); CK(e5rt_buffer_object_get_data_ptr(by, &py));
  if (((uintptr_t)px | (uintptr_t)py) % pg) { fprintf(stderr, "e5rt buffers not page aligned: %p %p\n", px, py); return 6; }
  id<MTLBuffer> A[2], X = [dev newBufferWithBytesNoCopy:px length:pbytes options:MTLResourceStorageModeShared deallocator:nil],
                Y = [dev newBufferWithBytesNoCopy:py length:pbytes options:MTLResourceStorageModeShared deallocator:nil],
                O = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!X || !Y) { fprintf(stderr, "newBufferWithBytesNoCopy failed\n"); return 7; }
  srand(1);
  for (int s = 0; s < 2; s++) {
    A[s] = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    __fp16 *a = (__fp16 *)A[s].contents; for (size_t i = 0; i < n; i++) a[i] = (__fp16)(((rand() % 256) - 128) / 64.0 * (s ? -1 : 1));
  }
  auto enc = ^(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> p, id<MTLBuffer> b0, id<MTLBuffer> b1) {
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setComputePipelineState:p];
    [e setBuffer:b0 offset:0 atIndex:0]; [e setBuffer:b1 offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; [e endEncoding];
  };

  // ---- mode cpu ----
  Op plain = make_op(dir, bx, by, NULL, NULL);
  std::vector<__fp16> ref[2]; std::vector<double> t_cpu, t_gpu1, t_ane, t_gpu2;
  for (int it = 0; it < N + 10; it++) {
    int s = it & 1; double t0 = now_ms();
    id<MTLCommandBuffer> cb = [q commandBuffer]; enc(cb, pp, A[s], X); [cb commit]; wait_cb(cb, "produce");
    double t1 = now_ms(); CK(e5rt_execution_stream_execute_sync(plain.stream)); double t2 = now_ms();
    cb = [q commandBuffer]; enc(cb, pc, Y, O); [cb commit]; wait_cb(cb, "consume"); double t3 = now_ms();
    if (it < 2) ref[s].assign((__fp16 *)O.contents, (__fp16 *)O.contents + n);
    if (it >= 10) { t_cpu.push_back(t3 - t0); t_gpu1.push_back(t1 - t0); t_ane.push_back(t2 - t1); t_gpu2.push_back(t3 - t2); }
  }
  double nz = 0; for (size_t i = 0; i < n; i++) nz += fabs((double)ref[0][i]);
  printf("{\"R\": %d, \"mode\": \"cpu\", \"round_ms\": %.4f, \"gpu_produce_ms\": %.4f, \"ane_ms\": %.4f, \"gpu_consume_ms\": %.4f, \"ref_mean_abs\": %.5f}\n",
         R, med(t_cpu), med(t_gpu1), med(t_ane), med(t_gpu2), nz / n);

  // ---- mode event ----
  id<MTLSharedEvent> g2a = [dev newSharedEvent], a2g = [dev newSharedEvent];
  void *dep, *done;
  CK(e5rt_async_event_create_from_iosurface_shared_event(&dep, "gpu2ane", g2a));
  CK(e5rt_async_event_create_from_iosurface_shared_event(&done, "ane2gpu", a2g));
  Op ev = make_op(dir, bx, by, dep, done);
  std::vector<double> t_ev; int bad = 0; double worst = 0;
  for (int it = 0; it < N + 10; it++) {
    int s = it & 1; uint64_t v = (uint64_t)it + 1; double t0 = now_ms();
    CK(e5rt_async_event_set_active_future_value(dep, v)); CK(e5rt_async_event_set_active_future_value(done, v));
    CK(e5rt_execution_stream_submit_async(ev.stream, ^ec(void) { return 0; }));
    id<MTLCommandBuffer> cb = [q commandBuffer];
    enc(cb, pp, A[s], X); [cb encodeSignalEvent:g2a value:v]; [cb encodeWaitForEvent:a2g value:v]; enc(cb, pc, Y, O);
    [cb commit]; wait_cb(cb, "event round");
    double t1 = now_ms(); if (it >= 10) t_ev.push_back(t1 - t0);
    const __fp16 *o = (const __fp16 *)O.contents; double d = 0;
    for (size_t i = 0; i < n; i += 97) d = fmax(d, fabs((double)o[i] - (double)ref[s][i]));
    worst = fmax(worst, d); if (d > 1e-3) bad++;
  }
  uint64_t lg = 0, la = 0; e5rt_async_event_get_last_signaled_value(dep, &lg); e5rt_async_event_get_last_signaled_value(done, &la);
  printf("{\"R\": %d, \"mode\": \"event\", \"round_ms\": %.4f, \"rounds_wrong\": %d, \"max_abs_diff\": %.5f, \"g2a\": %llu, \"a2g\": %llu, \"rounds\": %d}\n",
         R, med(t_ev), bad, worst, (unsigned long long)g2a.signaledValue, (unsigned long long)a2g.signaledValue, N + 10);
  return 0;
}}
