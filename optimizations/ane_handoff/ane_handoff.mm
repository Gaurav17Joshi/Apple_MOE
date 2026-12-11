// MLX extension: hand a GPU array to the ANE and back with no CPU in the loop (day 4, team request).
// One custom MLX primitive, AneCall. Its eval_gpu runs while MLX encodes the GPU stream's command buffer and adds,
// on MLX's own command buffer:
//   barrier (shared event signal+wait) -> blit x into the ANE's input buffer -> signal g2a=v
//   -> wait a2g=v (the ANE's completion) -> blit the ANE's output into the result array -> barrier
// and, from the CPU at encode time, submits the ANE op asynchronously with dependent event g2a=v and completion
// event a2g=v (Apple's private e5rt runtime, the one ANEForge uses; a Metal shared event is an IOSurfaceSharedEvent,
// which e5rt accepts). The CPU never waits for the GPU or the ANE. The ANE program is an ANEForge-emitted MIL dir.
// MLX and FreeToken are not modified: this links against the installed libmlx and uses its public C++ headers.
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "mlx/mlx.h"
#include "mlx/primitives.h"
#include "mlx/allocator.h"
#include "mlx/utils.h"
#include "mlx/backend/metal/device.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
using namespace mlx::core;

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
FN(e5rt_buffer_object_alloc, void **, uint64_t, uint32_t)
FN(e5rt_buffer_object_get_data_ptr, void *, void **)
FN(e5rt_execution_stream_create, void **)
FN(e5rt_execution_stream_encode_operation, void *, void *)
FN(e5rt_async_event_create_from_iosurface_shared_event, void **, const char *, id)
FN(e5rt_async_event_set_active_future_value, void *, uint64_t)
FN(e5rt_execution_stream_config_options_create, void **)
FN(e5rt_execution_stream_config_options_set_enable_low_latency_async_events, void *, int)
FN(e5rt_execution_stream_set_config_options, void *, void *)
typedef ec (*submit_async_t)(void *, id);
static submit_async_t e5rt_execution_stream_submit_async;
typedef const char *(*lastmsg_t)(void);
static lastmsg_t e5rt_get_last_error_message;
static void *fw = nullptr;

static void ck(ec e, const char *what) {
  if (e) throw std::runtime_error(std::string(what) + " failed: " +
                                  (e5rt_get_last_error_message ? e5rt_get_last_error_message() : "?"));
}
#define LOAD(name) do { name = (name##_t)dlsym(fw, #name); if (!name) throw std::runtime_error("missing " #name); } while (0)

static void load() {
  if (fw) return;
  fw = dlopen("/System/Library/PrivateFrameworks/Espresso.framework/Espresso", RTLD_NOW);
  if (!fw) throw std::runtime_error("dlopen Espresso failed");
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
  LOAD(e5rt_io_port_bind_buffer_object); LOAD(e5rt_buffer_object_alloc); LOAD(e5rt_buffer_object_get_data_ptr);
  LOAD(e5rt_execution_stream_create); LOAD(e5rt_execution_stream_encode_operation);
  LOAD(e5rt_async_event_create_from_iosurface_shared_event); LOAD(e5rt_async_event_set_active_future_value);
  LOAD(e5rt_execution_stream_config_options_create); LOAD(e5rt_execution_stream_config_options_set_enable_low_latency_async_events);
  LOAD(e5rt_execution_stream_set_config_options);
  e5rt_execution_stream_submit_async = (submit_async_t)dlsym(fw, "e5rt_execution_stream_submit_async");
  if (!e5rt_execution_stream_submit_async) throw std::runtime_error("missing submit_async");
}

struct Handoff {
  void *op = nullptr, *stream = nullptr, *dep = nullptr, *done = nullptr, *bx = nullptr, *by = nullptr;
  id<MTLBuffer> X, Y;
  id<MTLSharedEvent> g2a, a2g, bar;
  uint64_t v = 0, b = 0;
  size_t in_bytes = 0, out_bytes = 0;
  uint64_t calls = 0;
  bool zero_copy_out = false;
};
static std::vector<std::unique_ptr<Handoff>> H;

static int create(const std::string &dir, const std::string &in_port, const std::string &out_port, size_t in_bytes,
                  size_t out_bytes, bool low_latency, bool zero_copy_out) {
  load();
  auto h = std::make_unique<Handoff>();
  id<MTLDevice> dev = (__bridge id<MTLDevice>)(void *)metal::device(Device::gpu).mtl_device();
  std::string mil = dir + "/model.mil", cache = dir + "/cache";
  void *cfg, *comp, *opts, *lib, *fn, *oo, *pin, *pout;
  ck(e5rt_e5_compiler_config_options_create(&cfg), "config");
  e5rt_e5_compiler_config_options_set_cache_bundle_location(cfg, cache.c_str());
  ck(e5rt_e5_compiler_create_with_config(&comp, cfg), "compiler");
  ck(e5rt_e5_compiler_options_create(&opts), "options");
  e5rt_e5_compiler_options_set_compute_device_types_mask(opts, 4);  // ANE only
  e5rt_e5_compiler_options_set_segmenter(opts, "graph");
  ck(e5rt_e5_compiler_compile(comp, mil.c_str(), opts, &lib), "compile");
  ck(e5rt_program_library_retain_program_function(lib, "main", &fn), "function");
  ck(e5rt_precompiled_compute_op_create_options_create_with_program_function(&oo, fn), "op options");
  e5rt_precompiled_compute_op_create_options_set_operation_name(oo, "main");
  e5rt_precompiled_compute_op_create_options_set_allocate_intermediate_buffers(oo, 1);
  ck(e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options(&h->op, oo), "op");
  ck(e5rt_execution_stream_operation_retain_input_port(h->op, in_port.c_str(), &pin), "input port");
  ck(e5rt_execution_stream_operation_retain_output_port(h->op, out_port.c_str(), &pout), "output port");
  const size_t pg = 16384;
  auto alloc = [&](void **b, size_t n, id<MTLBuffer> __strong &m) {
    size_t pn = (n + pg - 1) / pg * pg; void *p;
    ck(e5rt_buffer_object_alloc(b, pn, 0), "buffer alloc"); ck(e5rt_buffer_object_get_data_ptr(*b, &p), "data ptr");
    if ((uintptr_t)p % pg) throw std::runtime_error("e5rt buffer not page aligned");
    m = [dev newBufferWithBytesNoCopy:p length:pn options:MTLResourceStorageModeShared deallocator:nil];
    if (!m) throw std::runtime_error("newBufferWithBytesNoCopy failed");
  };
  alloc(&h->bx, in_bytes, h->X); alloc(&h->by, out_bytes, h->Y);
  ck(e5rt_io_port_bind_buffer_object(pin, h->bx), "bind in"); ck(e5rt_io_port_bind_buffer_object(pout, h->by), "bind out");
  h->g2a = [dev newSharedEvent]; h->a2g = [dev newSharedEvent]; h->bar = [dev newSharedEvent];
  ck(e5rt_async_event_create_from_iosurface_shared_event(&h->dep, "mlx2ane", h->g2a), "dep event");
  ck(e5rt_async_event_create_from_iosurface_shared_event(&h->done, "ane2mlx", h->a2g), "done event");
  void *evs[1] = {h->dep};
  ck(e5rt_execution_stream_operation_bind_dependent_events(h->op, evs, 1), "bind dependent");
  ck(e5rt_execution_stream_operation_bind_completion_event(h->op, h->done), "bind completion");
  ck(e5rt_execution_stream_create(&h->stream), "stream");
  if (low_latency) {
    void *sc; ck(e5rt_execution_stream_config_options_create(&sc), "stream config");
    ck(e5rt_execution_stream_config_options_set_enable_low_latency_async_events(sc, 1), "low latency events");
    ck(e5rt_execution_stream_set_config_options(h->stream, sc), "set stream config");
  }
  h->zero_copy_out = zero_copy_out;
  ck(e5rt_execution_stream_encode_operation(h->stream, h->op), "encode");
  h->in_bytes = in_bytes; h->out_bytes = out_bytes;
  H.push_back(std::move(h));
  return (int)H.size() - 1;
}

class AneCall : public UnaryPrimitive {
 public:
  AneCall(Stream s, int h) : UnaryPrimitive(s), h_(h) {}
  void eval_cpu(const std::vector<array> &, array &) override { throw std::runtime_error("AneCall: GPU stream only"); }
  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    const array &x = inputs[0];
    Handoff *h = H.at(h_).get();
    if ((size_t)x.nbytes() != h->in_bytes || (size_t)out.nbytes() != h->out_bytes)
      throw std::runtime_error("AneCall: size mismatch");
    // zero_copy_out: the result array IS the ANE's output buffer (no blit). Safe on one stream: every later GPU op
    // is ordered after the ANE's completion, and the next call's ANE run starts only after everything before it.
    if (h->zero_copy_out) {
      out.set_data(allocator::Buffer((__bridge void *)h->Y), [](allocator::Buffer) {});
    } else {
      out.set_data(allocator::malloc(out.nbytes()));
    }
    auto &enc = metal::get_command_encoder(stream());
    enc.end_encoding();
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)(void *)enc.get_command_buffer();
    uint64_t b1 = ++h->b;  // everything MLX encoded before (incl. x's producer) completes first
    [cb encodeSignalEvent:h->bar value:b1]; [cb encodeWaitForEvent:h->bar value:b1];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:(__bridge id<MTLBuffer>)(void *)x.buffer().ptr() sourceOffset:(NSUInteger)x.offset()
              toBuffer:h->X destinationOffset:0 size:x.nbytes()];
    [bl endEncoding];
    uint64_t v = ++h->v;
    ck(e5rt_async_event_set_active_future_value(h->dep, v), "dep value");
    ck(e5rt_async_event_set_active_future_value(h->done, v), "done value");
    ck(e5rt_execution_stream_submit_async(h->stream, ^ec(void) { return 0; }), "submit");
    [cb encodeSignalEvent:h->g2a value:v];   // ANE starts when the GPU gets here
    [cb encodeWaitForEvent:h->a2g value:v];  // GPU continues when the ANE is done
    if (!h->zero_copy_out) {
      bl = [cb blitCommandEncoder];
      [bl copyFromBuffer:h->Y sourceOffset:0 toBuffer:(__bridge id<MTLBuffer>)(void *)out.buffer().ptr()
       destinationOffset:(NSUInteger)out.offset() size:out.nbytes()];
      [bl endEncoding];
    }
    uint64_t b2 = ++h->b;
    [cb encodeSignalEvent:h->bar value:b2]; [cb encodeWaitForEvent:h->bar value:b2];
    enc.add_temporary(x);
    h->calls++;
  }
  const char *name() const override { return "AneCall"; }
  bool is_equivalent(const Primitive &other) const override { return false; }

 private:
  int h_;
};

static array ane_call(const array &x, int h, const std::vector<int> &shape, const Stream &s) {
  if (x.dtype() != float16) throw std::runtime_error("AneCall: x must be float16");
  if (s.device != Device::gpu) throw std::runtime_error("AneCall: needs a GPU stream");
  array xs = contiguous(x, false, s);
  Shape sh(shape.begin(), shape.end());
  return array(sh, float16, std::make_shared<AneCall>(s, h), {xs});
}

NB_MODULE(_ane_handoff, m) {
  m.doc() = "GPU -> ANE -> GPU handoff on Metal shared events inside MLX's command buffers (no CPU waits)";
  m.def("create", &create, "dir"_a, "in_port"_a, "out_port"_a, "in_bytes"_a, "out_bytes"_a, "low_latency"_a = true,
        "zero_copy_out"_a = false);
  m.def("call", &ane_call, "x"_a, "handle"_a, "shape"_a, "stream"_a);
  m.def("calls", [](int h) { return H.at(h)->calls; }, "handle"_a);
}
