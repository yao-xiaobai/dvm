/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <unordered_map>
#include <cmath>
#include <vector>
#include "dvm.h"
#include "kernel.h"
#include "xkernel.h"
#include "ckernel.h"
#include "msprof.h"
#include "tuning.h"
#include "comm.h"
#include "schedule.h"

namespace dvm {
std::mutex g_rt_kernel_launch_mutex;
namespace {
static const BinarySOpType binary_map[kBinaryOpEnd] = {
  kEquals, kNotEquals, kGreaters,     kGreaterEquals, kLesss,    kLessEquals,   kAdds,         kBinarySOpEnd,
  kMuls,   kDivs,      kBinarySOpEnd, kMaximums,      kMinimums, kBinarySOpEnd, kBinarySOpEnd,
};

static const BinarySOpType lhs_val_binary_map[kBinaryOpEnd] = {
  kEquals, kNotEquals, kLesss,        kLessEquals, kGreaters, kGreaterEquals, kAdds,         kBinarySOpEnd,
  kMuls,   ksDiv,      kBinarySOpEnd, kMaximums,   kMinimums, kBinarySOpEnd,  kBinarySOpEnd,
};
static constexpr const char* kUnnamedDvmOp = "UnnamedDvmOp";
template <typename T>
struct TypeTrait {
  static constexpr DType ID = kTypeEnd;
  using code_t = uint8_t;
};
template <>
struct TypeTrait<int32_t> {
  static constexpr DType ID = kInt32;
  using code_t = uint32_t;
};
template <>
struct TypeTrait<float> {
  static constexpr DType ID = kFloat32;
  using code_t = uint32_t;
};
template <>
struct TypeTrait<Float16> {
  static constexpr DType ID = kFloat16;
  using code_t = uint16_t;
};
template <>
struct TypeTrait<BFloat16> {
  static constexpr DType ID = kBFloat16;
  using code_t = uint16_t;
};

union Union32 {
  uint32_t u;
  float f;
};

float ToFloat32(const Float16 &f16) {
  static constexpr uint16_t value_mask = 0x7fff;
  constexpr uint32_t mu_value = 113 << 23;
  Union32 magic;
  magic.u = mu_value;
  constexpr uint32_t exponent_adjust = ((127 - 15) << 23);
  constexpr uint32_t inf_extra_exp_adjust = ((128 - 16) << 23);
  constexpr uint32_t zero_extra_exp_adjust = (1 << 23);
  constexpr uint32_t sign_mask = 0x8000;
  constexpr unsigned int shifted_exp = (0x7c00 << 13);  // Exponent mask after shift.
  constexpr unsigned int exponent_bits = 13;
  constexpr unsigned int sign_bit_shift = 16;
  // Exponent/mantissa bits.
  Union32 f32;
  f32.u = (static_cast<uint32_t>(f16.int_value() & value_mask) << exponent_bits);
  // Just the exponent.
  unsigned int exp = (shifted_exp & f32.u);
  f32.u += exponent_adjust;
  // Handle exponent special cases.
  if (exp == shifted_exp) {
    // Inf/NaN, extra exp adjust.
    f32.u += inf_extra_exp_adjust;
  } else if (exp == 0) {
    // Zero/Denormal, extra exp adjust and renormalize.
    f32.u += zero_extra_exp_adjust;
    f32.f -= magic.f;
  }
  // Set sign bit.
  f32.u |= ((f16.int_value() & sign_mask) << sign_bit_shift);
  return f32.f;
}

uint16_t EncoderFP16(float f32) {
  static constexpr uint16_t nan_value = 0x7e00;
  static constexpr uint16_t inf_value = 0x7c00;
  constexpr uint32_t magic = {113 << 23};
  constexpr uint32_t f32infty_value = 255 << 23;
  Union32 f32infty;
  f32infty.u = f32infty_value;
  constexpr uint32_t f16max_value = (127 + 16) << 23;
  Union32 f16max;
  f16max.u = f16max_value;
  constexpr uint32_t denorm_magic_value = ((127 - 15) + (23 - 10) + 1) << 23;
  Union32 denorm_magic;
  denorm_magic.u = denorm_magic_value;
  constexpr unsigned int exponent_bits = 13;
  constexpr unsigned int sign_bit_shift = 16;
  constexpr unsigned int sign_mask = 0x80000000u;
  constexpr uint32_t rouding_bias_part1 = (static_cast<unsigned int>(15 - 127) << 23) + 0xfff;

  Union32 f;
  f.f = f32;
  unsigned int sign = f.u & sign_mask;
  f.u ^= sign;
  uint16_t result = 0;

  // NOTE all the integer compares in this function can be safely
  // compiled into signed compares since all operands are below
  // 0x80000000. Important if you want fast straight SSE2 code
  // (since there's no unsigned PCMPGTD).
  if (f.u >= f16max.u) {
    // Result is Inf or NaN (all exponent bits set).
    result = (f.u > f32infty.u) ? nan_value : inf_value;
  } else if (f.u < magic) {
    // (De)normalized number or zero; resulting FP16 is subnormal or zero.
    // Use a magic value to align our 10 mantissa bits at the bottom of
    // the float. as long as FP addition is round-to-nearest-even this
    // just works.
    f.f += denorm_magic.f;
    // And one integer subtract of the bias later, we have our final float!
    result = static_cast<uint16_t>(f.u - denorm_magic.u);
  } else {
    // Resulting mantissa is odd.
    unsigned int mant_odd = (f.u >> exponent_bits) & 1;
    // Update exponent, rounding bias part 1;
    f.u += rouding_bias_part1;
    // Rounding bias part 2;
    f.u += mant_odd;
    // Take the bits!
    result = static_cast<uint16_t>(f.u >> exponent_bits);
  }
  // Set sign bit.
  result |= static_cast<uint16_t>(sign >> sign_bit_shift);
  return result;
}

float ToFloat32(const BFloat16 &bf16) {
  union {
    float f32;
    uint32_t u32;
  };
  u32 = static_cast<uint32_t>(bf16.int_value()) << 16;
  return f32;
}

uint16_t EncoderBF16(float f32) {
  static constexpr uint16_t nan_value = 0x7fc0;
  if (std::isnan(f32)) {
    return nan_value;
  } else {
    union {
      uint32_t U32;
      float F32;
    };
    F32 = f32;
    uint32_t rounding_bias = ((U32 >> 16) & 1) + UINT32_C(0x7FFF);
    return static_cast<uint16_t>((U32 + rounding_bias) >> 16);
  }
}

template <typename T>
scode_t EncodeScalar(T scalar) {
  constexpr auto id = TypeTrait<T>::ID;
  if constexpr (id == kFloat16 || id == kBFloat16) {
    return scalar.int_value();
  } else {
    union Code {
      T val;
      typename TypeTrait<T>::code_t code;
    } data{scalar};
    return data.code;
  }
}

template <typename T>
scode_t EncodeScalar(T scalar, int type) {
  constexpr auto id = TypeTrait<T>::ID;
  if constexpr (id == kFloat16 || id == kBFloat16) {
    return scalar.int_value();
  } else {
    switch (type) {
      case kFloat16:
        return static_cast<Float16>(static_cast<float>(scalar)).int_value();
      case kBFloat16:
        return static_cast<BFloat16>(static_cast<float>(scalar)).int_value();
      case kFloat32:
        return EncodeScalar(static_cast<float>(scalar));
      case kInt32:
        return EncodeScalar(static_cast<int32_t>(scalar));
      default:
        return 0;
    }
  }
}

template <typename T>
bool isInteger(const T &value) {
  if constexpr (std::is_integral<T>::value) {
    return true;
  } else if constexpr (std::is_floating_point<T>::value) {
    return std::floor(value) == value;
  }
  return false;
}

template <typename T>
NDObject *PowS(Kernel *kernel, NDObject *obj, const T &value) {
  int32_t iter_num = std::abs(static_cast<int32_t>(value));
  if (iter_num == 0) {
    return kernel->Broadcast(static_cast<T>(1), obj->shape_ref_, obj->type_id_, false);
  }
  NDObject *res = nullptr;
  if (iter_num == 1) {
    res = kernel->Copy(obj);
  } else {
    while (iter_num) {
      if (iter_num & 1) {
        res = res == nullptr ? obj : kernel->Binary<BinaryOpType::kMul>(res, obj);
      }
      if (iter_num != 1) {
        obj = kernel->Binary<BinaryOpType::kMul>(obj, obj);
      }
      iter_num >>= 1;
    }
  }
  if (value < T(0)) {
    res = kernel->Unary<UnaryOpType::kReciprocal>(res);
  }
  return res;
}

inline Float16 operator/(const Float16 &a, const Float16 &b) {
  return Float16(static_cast<float>(a) / static_cast<float>(b));
}
inline Float16 operator-(const Float16 &a) {
  constexpr uint16_t sign_mask = 0x8000;
  return Float16(a.int_value() ^ sign_mask);
}
inline bool operator>(const Float16 &a, const Float16 &b) { return static_cast<float>(a) > static_cast<float>(b); }
inline bool operator<(const Float16 &a, const Float16 &b) { return static_cast<float>(a) < static_cast<float>(b); }

inline BFloat16 operator/(const BFloat16 &a, const BFloat16 &b) {
  return BFloat16(static_cast<float>(a) / static_cast<float>(b));
}
inline BFloat16 operator-(const BFloat16 &a) {
  constexpr uint16_t sign_mask = 0x8000;
  return BFloat16(a.int_value() ^ sign_mask);
}
inline bool operator>(const BFloat16 &a, const BFloat16 &b) { return static_cast<float>(a) > static_cast<float>(b); }
inline bool operator<(const BFloat16 &a, const BFloat16 &b) { return static_cast<float>(a) < static_cast<float>(b); }

template <typename T>
class BroadcastScalarRefOp : public BroadcastScalarOp {
 public:
  BroadcastScalarRefOp(T scalar, ShapeRef *shape_ref, DType type_id, NDObject *dummy_load)
      : BroadcastScalarOp(0, shape_ref, type_id, dummy_load), scalar_ref_(scalar) {}
  uint64_t Emit(VectorKernel &k) {
    scalar_ = EncodeScalar(*scalar_ref_, type_id_);
    return BroadcastScalarOp::Emit(k);
  }
  NDObject *Clone() override { return new BroadcastScalarRefOp<T>(scalar_ref_, shape_ref_, type_id_, lhs_); }

 private:
  T scalar_ref_;
};

template <typename T>
class CompareScalarRefOp : public CompareScalarOp {
 public:
  CompareScalarRefOp(int op_type, NDObject *input, T scalar_ref)
      : CompareScalarOp(op_type, input, 0), scalar_ref_(scalar_ref) {}

  uint64_t Emit(VectorKernel &k) override {
    scalar_ = EncodeScalar(*scalar_ref_, type_id_);
    return CompareScalarOp::Emit(k);
  }
  NDObject *Clone() override { return new CompareScalarRefOp<T>(cmp_op_, lhs_, scalar_ref_); }

 private:
  T scalar_ref_;
};

template <typename T>
class BinaryScalarRefOp : public BinaryScalarOp {
 public:
  BinaryScalarRefOp(int op_type, NDObject *input, T scalar_ref)
      : BinaryScalarOp(op_type, input, 0), scalar_ref_(scalar_ref) {}

  uint64_t Emit(VectorKernel &k) override {
    scalar_ = EncodeScalar(*scalar_ref_, type_id_);
    return BinaryScalarOp::Emit(k);
  }
  NDObject *Clone() override { return new BinaryScalarRefOp<T>(op_type_, lhs_, scalar_ref_); }

 private:
  T scalar_ref_;
};

template <BinaryOpType op_type>
NDObject *BinaryPromotion(Kernel *kernel, dvm::DType promote_dtype, NDObject *lhs, NDObject *rhs) {
  auto orig_dtype = lhs->type_id_;
  lhs = kernel->Cast(lhs, promote_dtype);
  rhs = kernel->Cast(rhs, promote_dtype);
  auto result = kernel->Binary<op_type>(lhs, rhs);
  return kernel->Cast(result, orig_dtype);
}

template <UnaryOpType op_type>
NDObject *UnaryPromotion(Kernel *kernel, dvm::DType promote_dtype, NDObject *lhs) {
  auto orig_dtype = lhs->type_id_;
  lhs = kernel->Cast(lhs, promote_dtype);
  auto result = kernel->Unary<op_type>(lhs);
  return kernel->Cast(result, orig_dtype);
}

template <BinaryOpType op_type, typename T, bool rhs_val>
NDObject *GetBinaryS(Kernel *kernel, T val, NDObject *input) {
  auto vkernel = kernel->GetImpl();
  if constexpr (op_type == BinaryOpType::kAdd || op_type == BinaryOpType::kMul || op_type == BinaryOpType::kMinimum ||
                op_type == BinaryOpType::kMinimum) {
    NDObject *obj;
    if constexpr (std::is_pointer<T>::value) {
      obj = new BinaryScalarRefOp<T>(binary_map[op_type], input, val);
    } else {
      obj = new BinaryScalarOp(binary_map[op_type], input, EncodeScalar(val, input->type_id_));
    }
    vkernel->Append(obj);
    return obj;
  } else if constexpr (op_type == BinaryOpType::kDiv) {
    if (input->type_id_ == kBFloat16) {
      auto result = GetBinaryS<op_type, T, rhs_val>(kernel, val, kernel->Cast(input, kFloat32));
      return kernel->Cast(result, input->type_id_);
    }
    NDObject *obj;
    if constexpr (std::is_pointer<T>::value) {
      obj = new BinaryScalarRefOp<T>(rhs_val ? binary_map[op_type] : lhs_val_binary_map[op_type], input, val);
    } else {
      obj = new BinaryScalarOp(rhs_val ? binary_map[op_type] : lhs_val_binary_map[op_type], input,
                               EncodeScalar(val, input->type_id_));
    }
    vkernel->Append(obj);
    return obj;
  } else if constexpr (op_type == BinaryOpType::kEqual || op_type == BinaryOpType::kNotEqual ||
                       op_type == BinaryOpType::kGreater || op_type == BinaryOpType::kGreaterEqual ||
                       op_type == BinaryOpType::kLess || op_type == BinaryOpType::kLessEqual) {
    auto type_id = input->type_id_;
    if (type_id != kInt32 || g_system.Arch() == kAiCore_C310) {
      NDObject *obj;
      if constexpr (std::is_pointer<T>::value) {
        obj = new CompareScalarRefOp<T>(rhs_val ? binary_map[op_type] : lhs_val_binary_map[op_type], input, val);
      } else {
        obj = new CompareScalarOp(rhs_val ? binary_map[op_type] : lhs_val_binary_map[op_type], input,
                                  EncodeScalar(val, type_id));
      }
      vkernel->Append(obj);
      return obj;
    }
    return nullptr;
  } else if constexpr (op_type == BinaryOpType::kPow) {
    if constexpr (std::is_pointer<T>::value) {
      return nullptr;
    } else {
      if constexpr (rhs_val) {
        if (isInteger(val)) {
          return PowS(kernel, input, val);
        }
      } else if (val > T(0)) {
        if (input->type_id_ != kFloat32) {
          auto result = GetBinaryS<BinaryOpType::kPow, float, false>(kernel, static_cast<float>(val),
                                                                     kernel->Cast(input, kFloat32));
          return kernel->Cast(result, input->type_id_);
        }
        auto tmp = GetBinaryS<BinaryOpType::kMul, float, true>(kernel, std::log(static_cast<float>(val)), input);
        return kernel->Unary<UnaryOpType::kExp>(tmp);
      }
      return nullptr;
    }
  } else if constexpr (op_type == BinaryOpType::kSub) {
    if constexpr (std::is_pointer<T>::value) {
      return nullptr;
    } else {
      if constexpr (rhs_val) {
        return GetBinaryS<BinaryOpType::kAdd, T, true>(kernel, -val, input);
      } else {
        auto neg_input = GetBinaryS<BinaryOpType::kMul, T, true>(kernel, static_cast<T>(-1), input);
        return GetBinaryS<BinaryOpType::kAdd, T, true>(kernel, val, neg_input);
      }
    }
  }
  return nullptr;
}

class NDSliceLoad : public NDViewLoad {
 public:
  NDSliceLoad(void *src, ShapeRef *src_ref, ShapeRef *start_ref, ShapeRef *size_ref, DType type_id)
      : NDViewLoad(src, size_ref, &stride_data_, &offset_data_, type_id), start_ref_(start_ref), src_ref_(src_ref) {
    MESS(offset_data_, 10);
  }
  void Normalize(std::vector<NDObject *> &run_ops) {
    stride_data_[src_ref_->size - 1] = 1;
    for (size_t i = src_ref_->size - 1; i > 0; --i) {
      stride_data_[i - 1] = stride_data_[i] * src_ref_->data[i];
    }
    offset_data_ = 0;
    if (start_ref_) {
      ASSERT(start_ref_->size == src_ref_->size);
      auto get_start = [this](size_t idx) -> int64_t {
        auto start = start_ref_->data[idx];
        return start >= 0 ? start : start + src_ref_->data[idx];
      };
      offset_data_ = get_start(start_ref_->size - 1);
      for (size_t i = src_ref_->size - 1; i > 0; --i) {
        offset_data_ += stride_data_[i - 1] * get_start(i - 1);
      }
    }
    NDViewLoad::Normalize(run_ops);
  }
  NDObject *Clone() override { return new NDSliceLoad(addr_.gm, src_ref_, start_ref_, shape_ref_, type_id_); }

 protected:
  ShapeRef *start_ref_;
  ShapeRef *src_ref_;
  ShapeWithRef stride_data_;
  int64_t offset_data_;
};

class NDStridedSliceLoad : public NDSliceLoad {
 public:
  NDStridedSliceLoad(void *src, ShapeRef *src_ref, ShapeRef *start_ref, ShapeRef *end_ref, ShapeRef *step_ref,
                     DType type_id = kFloat32)
      : NDSliceLoad(src, src_ref, start_ref, &shape_, type_id), end_ref_(end_ref), step_ref_(step_ref) {}
  void Normalize(std::vector<NDObject *> &run_ops) {
    ASSERT(std::all_of(step_ref_->data, step_ref_->data + step_ref_->size, [](int64_t i) { return i == 1; }));
    shape_.Resize(src_ref_->size);
    for (size_t i = 0; i < src_ref_->size; i++) {
      int64_t end = end_ref_->data[i] < 0 ? end_ref_->data[i] + src_ref_->data[i] : end_ref_->data[i];
      int64_t start = start_ref_ == nullptr
                        ? 0
                        : (start_ref_->data[i] < 0 ? start_ref_->data[i] + src_ref_->data[i] : start_ref_->data[i]);
      shape_[i] = std::min(end, src_ref_->data[i]) - start;
    }
    NDSliceLoad::Normalize(run_ops);
  }
  NDObject *Clone() override { return new NDStridedSliceLoad(addr_.gm, shape_ref_, src_stride_ref_, end_ref_, step_ref_, type_id_); }

 private:
  ShapeWithRef shape_;
  ShapeRef *end_ref_;
  ShapeRef *step_ref_;
};

class ReshapeRankOp : public ReshapeOp {
 public:
  ReshapeRankOp(NDObject *input, const Communicator *comm) : ReshapeOp(input, nullptr), comm_(comm) {
    shape_ref_ = input->shape_ref_;
  }
  void Normalize(std::vector<NDObject *> &run_ops) {
    size_t last_idx = lhs_->nd_.size() - 1;
    for (size_t i = 0; i < last_idx; ++i) {
      ndd_.dims[i] = lhs_->nd_[i];
    }
    auto last_dim = lhs_->nd_[last_idx];
    auto rank_size = comm_->GetRankSize();
    if (last_dim != rank_size) {
      ndd_.dims[last_idx] = last_dim / rank_size;
      last_idx++;
    }
    ndd_.dims[last_idx] = rank_size;
    ndd_.dims.resize(last_idx + 1);
  }
  NDObject *Clone() override { return new ReshapeRankOp(lhs_, comm_); }
  const Communicator *comm_;
};
}  // namespace

Float16::Float16(float v) : Float16(EncoderFP16(v)) {}
Float16::Float16(int32_t v) : Float16(static_cast<float>(v)) {}
Float16::operator float() const { return ToFloat32(*this); }
Float16::operator int32_t() const { return static_cast<int32_t>(ToFloat32(*this)); }

BFloat16::BFloat16(float v) : BFloat16(EncoderBF16(v)) {}
BFloat16::BFloat16(int32_t v) : BFloat16(static_cast<float>(v)) {}
BFloat16::operator float() const { return ToFloat32(*this); }
BFloat16::operator int32_t() const { return static_cast<int32_t>(ToFloat32(*this)); }

Comm::~Comm() {
  if (comm_) delete comm_;
}

bool Comm::Init(int rank_id, int rank_size, int comm_type, const uint32_t *group_ranks) {
  if (comm_) {
    delete comm_;
  }
  if (comm_type == Comm::kMemory) {
    comm_ = new MemoryComm(rank_id, rank_size, group_ranks);
    if (!static_cast<MemoryComm *>(comm_)->Init()) return false;
  } else if (comm_type == Comm::kHccl) {
    // TODO: create hccl_comm
    comm_ = new HcclComm(nullptr);
  } else {
    ASSERT(comm_type == Comm::kDummy);
    comm_ = new DummyComm(rank_id, rank_size);
  }
  return true;
}

void Comm::Init(void *hccl_comm) {
  if (comm_) {
    delete comm_;
  }
  comm_ = new HcclComm(hccl_comm);
}

#define ASSERT_KTYPE_SPLIT(type) \
  ASSERT(type == KernelType::kEager || type == KernelType::kStaticSplit || type == KernelType::kDynSplit)

Kernel::Kernel() : kernel_{nullptr}, msprof_helper_{nullptr}, op_name_{kUnnamedDvmOp}, op_fullname_{kUnnamedDvmOp} {
  g_system.Init();
}

Kernel::~Kernel() {
  delete kernel_;
  delete msprof_helper_;
}

void Kernel::Reset(KernelType type) {
  if (kernel_) {
    delete kernel_;
  }
  switch (type) {
    case kStaticShape:
      kernel_ = new VKernelS();
      break;
    case kDynShape:
      kernel_ = new VKernelD();
      break;
    case kStaticParallel:
      kernel_ = new VKernelP();
      break;
    case kStaticMix:
      kernel_ = new MixKernel();
      break;
    case kDynMix:
      kernel_ = new DynMixKernel();
      break;
    case kStaticSpec:
      kernel_ = new SpecVector<false>(kStaticSpec);
      break;
    case kDynSpec:
      kernel_ = new SpecVector<true>(kDynSpec);
      break;
    case kStaticSplit:
      kernel_ = new SplitGraphS(false);
      break;
    case kDynSplit:
      kernel_ = new SplitGraphD();
      break;
    case kEager:
      kernel_ = new VKernelE();
      break;
    case kStaticSplitW:
      kernel_ = new SplitGraphS(true);
      break;
    case kDynSplitW:
      kernel_ = new SplitGraphDW();
      break;
    case kEagerSplitW:
      kernel_ = new SplitEagerW();
      break;
    case kSchedule:
      kernel_ = new SchKernel();
      break;
    default:
      ASSERT(0);
      break;
  }
}

NDObject *Kernel::Load(void *addr, ShapeRef *shape, DType type) {
  NDObject *obj = new NDLoad(addr, shape, type);
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::Load(void *addr, ShapeRef *shape, ShapeRef *stride, const int64_t *offset, DType type) {
  NDObject *obj;
  if (stride) {
    obj = new NDViewLoad(addr, shape, stride, offset, type);
  } else {
    obj = new NDLoad(addr, shape, type);
  }
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::SliceLoad(void *addr, ShapeRef *shape, ShapeRef *start, ShapeRef *size, DType type) {
  auto obj = new NDSliceLoad(addr, shape, start, size, type);
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::StridedSliceLoad(void *addr, ShapeRef *shape, ShapeRef *start, ShapeRef *end, ShapeRef *step,
                                   DType type) {
  auto obj = new NDStridedSliceLoad(addr, shape, start, end, step, type);
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::MultiLoad(void *addr, ShapeRef *shape, DType type, const Comm *comm) {
  NDObject *obj = new NDMultiLoad(static_cast<uint8_t *>(addr), shape, type, comm->GetImpl());
  kernel_->Append(obj);
  return obj;
}

template <UnaryOpType op_type>
NDObject *Kernel::Unary(NDObject *input) {
  switch (input->type_id_) {
    case kBool:
      return UnaryPromotion<op_type>(this, DType::kFloat16, input);
    case kBFloat16:
      return UnaryPromotion<op_type>(this, DType::kFloat32, input);
    case kFloat16: {
      if constexpr (op_type >= UnaryOpType::kRound && op_type <= UnaryOpType::kTrunc) {
        return UnaryPromotion<op_type>(this, DType::kFloat32, input);
      }
      break;
    }
    case kInt32: {
      if constexpr (op_type == UnaryOpType::kAbs) {
        if (g_system.Arch() == kAiCore_C220) {
          return Binary<BinaryOpType::kMaximum>(input, Binary<BinaryOpType::kMul>(input, -1));
        }
      }
      break;
    }
    default:
      break;
  }
  if constexpr (op_type == UnaryOpType::kLogicalNot) {
    return Binary<BinaryOpType::kSub>(1, input);
  }
  if constexpr (op_type == UnaryOpType::kReciprocal) {
    return Binary<BinaryOpType::kDiv>(1, input);
  }
  NDObject *obj = new UnaryOp(op_type, input);
  kernel_->Append(obj);
  return obj;
}

#define DEF_UNARY(op) template NDObject *Kernel::Unary<op>(NDObject *)
DEF_UNARY(UnaryOpType::kSqrt);
DEF_UNARY(UnaryOpType::kAbs);
DEF_UNARY(UnaryOpType::kLog);
DEF_UNARY(UnaryOpType::kExp);
DEF_UNARY(UnaryOpType::kReciprocal);
DEF_UNARY(UnaryOpType::kIsFinite);
DEF_UNARY(UnaryOpType::kLogicalNot);
DEF_UNARY(UnaryOpType::kRound);
DEF_UNARY(UnaryOpType::kFloor);
DEF_UNARY(UnaryOpType::kCeil);
DEF_UNARY(UnaryOpType::kTrunc);

template <BinaryOpType op_type, typename L, typename R>
NDObject *Kernel::Binary(L lhs, R rhs) {
  if constexpr (!std::is_same<L, NDObject *>::value) {
    if (rhs->type_id_ == kBool) {
      return Cast(Binary<op_type>(lhs, Cast(rhs, kFloat16)), kBool);
    }
    NDObject *obj = GetBinaryS<op_type, L, false>(this, lhs, rhs);
    if (obj == nullptr) {
      return Binary<op_type>(Broadcast(lhs, rhs->shape_ref_, rhs->type_id_, false), rhs);
    }
    return obj;
  } else if constexpr (!std::is_same<R, NDObject *>::value) {
    if (lhs->type_id_ == kBool) {
      return Cast(Binary<op_type>(Cast(lhs, kFloat16), rhs), kBool);
    }
    NDObject *obj = GetBinaryS<op_type, R, true>(this, rhs, lhs);
    if (obj == nullptr) {
      return Binary<op_type>(lhs, Broadcast(rhs, lhs->shape_ref_, lhs->type_id_, false));
    }
    return obj;
  } else {
    switch (lhs->type_id_) {
      case kBool:
        return BinaryPromotion<op_type>(this, DType::kFloat16, lhs, rhs);
      case kBFloat16: {
        if constexpr (op_type == BinaryOpType::kPow || op_type == BinaryOpType::kDiv) {
          return BinaryPromotion<op_type>(this, DType::kFloat32, lhs, rhs);
        }
        break;
      }
      case kFloat16: {
        if constexpr (op_type == BinaryOpType::kPow) {
          return BinaryPromotion<op_type>(this, DType::kFloat32, lhs, rhs);
        }
        break;
      }
      case kInt32: {
        if (g_system.Arch() == kAiCore_C220) {
          if constexpr (op_type == kGreaterEqual) {
            return Binary<BinaryOpType::kEqual>(Binary<BinaryOpType::kMaximum>(lhs, rhs), lhs);
          } else if constexpr (op_type == kLess) {
            return Binary<BinaryOpType::kNotEqual>(Binary<BinaryOpType::kMaximum>(lhs, rhs), lhs);
          } else if constexpr (op_type == kLessEqual) {
            return Binary<BinaryOpType::kEqual>(Binary<BinaryOpType::kMinimum>(lhs, rhs), lhs);
          } else if constexpr (op_type == kGreater) {
            return Binary<BinaryOpType::kNotEqual>(Binary<BinaryOpType::kMinimum>(lhs, rhs), lhs);
          }
        }
        break;
      }
      default:
        break;
    }
    NDObject *obj;
    if constexpr (op_type == BinaryOpType::kPow) {
      obj = new PowerOp(lhs, rhs);
    } else if constexpr (static_cast<int>(op_type) < V_CMP_ALL) {
      obj = new CompareOp(op_type, lhs, rhs);
    } else {
      obj = new BinaryOp(op_type, lhs, rhs);
    }
    kernel_->Append(obj);
    return obj;
  }
}

#define DEF_BINARY(op)  \
  template NDObject *Kernel::Binary<op>(NDObject *, NDObject *); \
  template NDObject *Kernel::Binary<op>(NDObject *, float);      \
  template NDObject *Kernel::Binary<op>(NDObject *, int32_t);    \
  template NDObject *Kernel::Binary<op>(NDObject *, Float16);    \
  template NDObject *Kernel::Binary<op>(NDObject *, BFloat16);   \
  template NDObject *Kernel::Binary<op>(float, NDObject *);      \
  template NDObject *Kernel::Binary<op>(int32_t, NDObject *);    \
  template NDObject *Kernel::Binary<op>(Float16, NDObject *);    \
  template NDObject *Kernel::Binary<op>(BFloat16, NDObject *);   \
  template NDObject *Kernel::Binary<op>(NDObject *, float *);    \
  template NDObject *Kernel::Binary<op>(NDObject *, int32_t *);  \
  template NDObject *Kernel::Binary<op>(NDObject *, int64_t *);  \
  template NDObject *Kernel::Binary<op>(NDObject *, Float16 *);  \
  template NDObject *Kernel::Binary<op>(NDObject *, BFloat16 *); \
  template NDObject *Kernel::Binary<op>(float *, NDObject *);    \
  template NDObject *Kernel::Binary<op>(int32_t *, NDObject *);  \
  template NDObject *Kernel::Binary<op>(int64_t *, NDObject *);  \
  template NDObject *Kernel::Binary<op>(Float16 *, NDObject *);  \
  template NDObject *Kernel::Binary<op>(BFloat16 *, NDObject *)

DEF_BINARY(BinaryOpType::kEqual);
DEF_BINARY(BinaryOpType::kNotEqual);
DEF_BINARY(BinaryOpType::kGreater);
DEF_BINARY(BinaryOpType::kGreaterEqual);
DEF_BINARY(BinaryOpType::kLess);
DEF_BINARY(BinaryOpType::kLessEqual);
DEF_BINARY(BinaryOpType::kAdd);
DEF_BINARY(BinaryOpType::kSub);
DEF_BINARY(BinaryOpType::kMul);
DEF_BINARY(BinaryOpType::kDiv);
DEF_BINARY(BinaryOpType::kPow);
DEF_BINARY(BinaryOpType::kMaximum);
DEF_BINARY(BinaryOpType::kMinimum);
DEF_BINARY(BinaryOpType::kLogicalAnd);
DEF_BINARY(BinaryOpType::kLogicalOr);

NDObject *Kernel::Select(NDObject *cond, NDObject *lhs, NDObject *rhs) {
  if (cond->type_id_ != lhs->type_id_) {
    cond = this->Cast(cond, lhs->type_id_);
  }
  auto obj = new SelectOp(cond, lhs, rhs);
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::Cast(NDObject *input, DType type) {
  static const int g_cast_staff_type[kTypeEnd][kTypeEnd] = {
    {-1, -1, kFloat16, kFloat16, kFloat16},  // V_BOOL
    {-1, -1, kFloat32, -1, -1},              // V_FLOAT16
    {kFloat32, kFloat32, -1, -1, -1},        // V_BFLOAT16
    {kFloat16, -1, -1, -1, -1},              // V_FLOAT32
    {kFloat16, -1, kFloat32, -1, -1},        // V_INT32
    {-1, -1, -1, -1, -1},                    // V_INT64
  };
  if (input->type_id_ == type) {
    return input;
  }
  auto input_obj_type = input->GetObjectType();
  if (type == kBool && input_obj_type != kCompare && input_obj_type != kCompareS) {
    if (input->type_id_ == kBFloat16 && g_system.Arch() == kAiCore_C220) {
      input = Cast(input, kFloat32);
    }
    input = Binary<BinaryOpType::kNotEqual>(input, 0);
  }
  auto stuff_type = g_cast_staff_type[input->type_id_][type];
  while (stuff_type != -1) {
    input = new CastOp(input, static_cast<DType>(stuff_type));
    kernel_->Append(input);
    stuff_type = g_cast_staff_type[input->type_id_][type];
  }
  auto obj = new CastOp(input, type);
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::Copy(NDObject *input) {
  auto obj = new CopyOp(input);
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::ElemAny(NDObject *input) {
  auto obj = new ElementAnyOp(input);
  kernel_->Append(obj);
  return obj;
}

template <typename T>
NDObject *Kernel::Broadcast(T val, ShapeRef *shape, DType type, bool dummy_load) {
  NDObject *load = nullptr;
  if (dummy_load) {
    load = new NDLoadDummy(type);
    kernel_->Append(load);
  }
  NDObject *obj;
  if constexpr (std::is_pointer<T>::value) {
    obj = new BroadcastScalarRefOp<T>(val, shape, type, load);
  } else {
    obj = new BroadcastScalarOp(EncodeScalar(val, type), shape, type, load);
  }
  kernel_->Append(obj);
  return obj;
}

template NDObject *Kernel::Broadcast<float>(float val, ShapeRef *shape, DType type, bool dummy_load);
template NDObject *Kernel::Broadcast<int32_t>(int32_t val, ShapeRef *shape, DType type, bool dummy_load);
template NDObject *Kernel::Broadcast<Float16>(Float16 val, ShapeRef *shape, DType type, bool dummy_load);
template NDObject *Kernel::Broadcast<BFloat16>(BFloat16 val, ShapeRef *shape, DType type, bool dummy_load);
template NDObject *Kernel::Broadcast<float *>(float *val, ShapeRef *shape, DType type, bool dummy_load);
template NDObject *Kernel::Broadcast<int32_t *>(int32_t *val, ShapeRef *shape, DType type, bool dummy_load);
template NDObject *Kernel::Broadcast<int64_t *>(int64_t *val, ShapeRef *shape, DType type, bool dummy_load);
template NDObject *Kernel::Broadcast<Float16 *>(Float16 *val, ShapeRef *shape, DType type, bool dummy_load);
template NDObject *Kernel::Broadcast<BFloat16 *>(BFloat16 *val, ShapeRef *shape, DType type, bool dummy_load);

NDObject *Kernel::Broadcast(NDObject *input, ShapeRef *shape) {
  if (input->type_id_ == DType::kBool) {
    auto cast1 = Cast(input, DType::kFloat16);
    auto obj = Broadcast(cast1, shape);
    auto cast2 = Cast(obj, DType::kBool);
    return cast2;
  }
  auto obj = new BroadcastOp(input, shape);
  kernel_->Append(obj);
  return obj;
}

template <typename T>
NDObject *Kernel::OneHot(NDObject *indices, ShapeRef *depth, int axis, T on_value, T off_value) {
  auto on_code = EncodeScalar(on_value);
  auto off_code = EncodeScalar(off_value);
  auto obj = new OneHotOp(indices, depth, axis, on_code, off_code, TypeTrait<T>::ID);
  kernel_->Append(obj);
  return obj;
}

template NDObject *Kernel::OneHot<float>(NDObject *, ShapeRef *, int, float, float);
template NDObject *Kernel::OneHot<int32_t>(NDObject *, ShapeRef *, int, int32_t, int32_t);
template NDObject *Kernel::OneHot<Float16>(NDObject *, ShapeRef *, int, Float16, Float16);
template NDObject *Kernel::OneHot<BFloat16>(NDObject *, ShapeRef *, int, BFloat16, BFloat16);

NDObject *Kernel::Reshape(NDObject *input, ShapeRef *shape) {
  auto obj = new ReshapeOp(input, shape);
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::_Reduce(int op_type, NDObject *input, ShapeRef *dims, bool keepdims) {
  if (input->type_id_ != DType::kFloat32 && op_type == kSum) {
    return nullptr;
  }
  auto obj = new ReduceOp(input, op_type, dims, keepdims);
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::Store(void *addr, NDObject *input) {
  if (input->IsLoad()) {
    input = Copy(input);
  }
  auto ktype = kernel_->KType();
  if (ktype == kEager) {
    if (auto store = VKernelE::GetStore(input)) {
      store->addr_.gm = addr;
      store->flags_ |= OBJ_FLAG_EAGER;
      return store;
    }
  }
  NDObject *obj = new NDStore(addr, input);
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::PadStore(void *addr, NDObject *input, int64_t pad_size) {
  NDObject *obj = new NDPadStore(addr, input, pad_size);
  kernel_->Append(obj);
  return obj;
}

void Kernel::SetStoreInplace(NDObject *store) {
  ASSERT_KTYPE_SPLIT(kernel_->KType());
  _SplitKernel::SetStoreInplace(store, 1);
}

NDObject *Kernel::_AllReduce(int op_type, NDObject *input, const Comm *comm) {
  NDObject *obj;
  if (input->type_id_ == DType::kBFloat16) {
    obj = new AllReduceOp<true>(op_type, input, comm->GetImpl());
  } else {
    obj = new AllReduceOp<false>(op_type, input, comm->GetImpl());
  }
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::AllGather(NDObject *input, const Comm *comm) {
  NDObject *obj = new AllGatherOp(input, comm->GetImpl());
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::AllGatherV2(NDObject *input, const Comm *comm) {
  NDObject *obj = new AllGatherV2Op(input, comm->GetImpl());
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::ReduceScatter(NDObject *input, const Comm *comm) {
  if (input->obj_id_ != ObjectType::kMultiLoad) {
    input = new ReshapeRankOp(input, comm->GetImpl());
    kernel_->Append(input);
  }
  NDObject *obj = new ReduceScatterOp(input, comm->GetImpl());
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::MatMul(NDObject *lhs, NDObject *rhs, bool trans_a, bool trans_b, NDObject *bias) {
  CubeOp *obj = new CubeOp(lhs, rhs, trans_a, trans_b, bias);
  if (kernel_->KType() == KernelType::kEager) {
    return static_cast<VKernelE *>(kernel_)->AppendCube(obj);
  }
  kernel_->Append(obj);
  return obj;
}

NDObject *Kernel::GroupedMatMul(NDObject *lhs, NDObject *rhs, bool trans_a, bool trans_b, NDObject *bias,
                                NDObject *group_list, GroupType group_type, GroupListType group_list_type) {
  GmmOp *obj = new GmmOp(lhs, rhs, trans_a, trans_b, bias, group_list, group_type, group_list_type);
  if (kernel_->KType() == KernelType::kEager) {
    return static_cast<VKernelE *>(kernel_)->AppendCube(obj);
  }
  kernel_->Append(obj);
  return obj;
}

int Kernel::ParallelNext() {
  if (kernel_->KType() == KernelType::kStaticParallel) {
    static_cast<VKernelP *>(kernel_)->AppendNext();
  } else {
    ASSERT(0);
  }
  return 0;
}

void Kernel::SpecNext() { static_cast<_SpecVector *>(kernel_)->Next(); }

ShapeRef *Kernel::GetShape(NDObject *op) const { return op->shape_ref_; }

DType Kernel::GetDType(NDObject *op) const { return op->type_id_; }

uint64_t Kernel::CodeGen() {
  uint64_t ws_size = kernel_->CodeGen();
  return kernel_->code_.ReserveWorkspace(ws_size);
}

void Kernel::Infer() {
  auto ktype = kernel_->KType();
  if (ktype == KernelType::kStaticSplit || ktype == KernelType::kDynSplit) {
    static_cast<_SplitGraph *>(kernel_)->Infer();
  } else if (ktype == KernelType::kDynShape) {
    auto dyn_kernel = static_cast<VKernelD *>(kernel_);
    dyn_kernel->Normalize(false);
  }
}

int Kernel::Launch(void *workspace, void *stream) {
  auto &code = kernel_->code_;
  code.RelocBinds(workspace);
  return code.Launch(workspace, stream);
}

void Kernel::SetOpName(const char *op_name, const char *op_fullname) {
  op_fullname_ = op_fullname;
  op_name_ = op_name;
}

int Kernel::Launch(const RelocTable &reloc_table, void **inputs, void **outputs, void *workspace, void *stream) {
  auto launch = [&]() {
    auto loads = reinterpret_cast<NDAccess **>(reloc_table.inputs);
    for (size_t i = 0; i < reloc_table.inputs_size; ++i) {
      (*loads++)->addr_.Reloc(*inputs++);
    }

    auto stores = reinterpret_cast<NDAccess **>(reloc_table.outputs);
    for (size_t i = 0; i < reloc_table.outputs_size; ++i) {
      (*stores++)->addr_.Reloc(*outputs++);
    }

    auto &code = kernel_->code_;
    code.RelocBinds(workspace);
    return code.Launch(workspace, stream);
  };

  if (!g_system.enable_profile_) {
    return launch();
  }
  if (msprof_helper_ == nullptr) {
    msprof_helper_ = new MsprofHelper();
    auto &info = msprof_helper_->info_;
    info.op_name = op_name_;
    info.op_fullname = op_fullname_;
    info.block_dim = kernel_->code_.block_dim_;
    auto loads = reinterpret_cast<NDAccess **>(reloc_table.inputs);
    for (size_t i = 0; i < reloc_table.inputs_size; ++i) {
      info.AppendInput(*loads++);
    }
    auto stores = reinterpret_cast<NDAccess **>(reloc_table.outputs);
    for (size_t i = 0; i < reloc_table.outputs_size; ++i) {
      info.AppendOutput(*stores++);
    }
    msprof_helper_->InitReportNode();
  } else if (kernel_->KType() == kDynShape) {
    msprof_helper_->UpdateReportNode(kernel_->code_.block_dim_);
  }
  {
    std::lock_guard<std::mutex> lock(g_rt_kernel_launch_mutex);
    ScopedValueGuard<LaunchFunc> guard(g_system.rt_kernel_launch_, [real_rt_launch = g_system.rt_kernel_launch_, this](
                                                                     const void *stub, auto &&...rest_args) {
      uint32_t target = reinterpret_cast<const uint8_t *>(stub) - reinterpret_cast<uint8_t *>(&g_system);
      msprof_helper_->Update(target);
      auto ret = real_rt_launch(stub, std::forward<decltype(rest_args)>(rest_args)...);
      msprof_helper_->ReportTask();
      return ret;
    });
    return launch();
  }
}

int Kernel::Launch(void *stream) {
  ASSERT_KTYPE_SPLIT(kernel_->KType());
  auto kernel = static_cast<_SplitKernel *>(kernel_);
  if (!g_system.enable_profile_) {
    kernel->Launch(stream);
  } else {
    int kernel_begin, kernel_end;
    const auto &kernels = kernel->GetKernels(kernel_begin, kernel_end);
    for (int i = kernel_begin; i < kernel_end; ++i) {
      MsprofHelper msprof_helper;
      auto &info = msprof_helper.info_;
      auto vector_kernel = reinterpret_cast<VectorKernel *>(kernels[i]);
      info.block_dim = vector_kernel->code_.block_dim_;
      auto target = vector_kernel->code_.target_;
      std::ostringstream oss;
      oss << "Dvm";
      std::vector<NDObject *> inputs;
      std::vector<NDObject *> outputs;
      if (target > Code::kTargetVec) {
        auto cube_op = _SplitKernel::GetCubeOp(kernels[i]);
        if (cube_op) {
          cube_op->Dump(false, oss);
          inputs.emplace_back(cube_op->lhs_);
          inputs.emplace_back(cube_op->rhs_);
          if (cube_op->bias_) {
            inputs.emplace_back(cube_op->bias_);
          }
          if (cube_op->output_->IsStore()) {
            outputs.emplace_back(cube_op->output_);
          }
        }
      }
      for (auto op : vector_kernel->objects_) {
        if (op->IsLoad()) {
          inputs.emplace_back(op);
        } else if (op->IsStore()) {
          outputs.emplace_back(op);
        }
        if (op->GetObjectType() != kStore && op->GetObjectType() != kLoad) {
          op->Dump(false, oss);
        }
      }
      for (auto op : inputs) {
        if (op->flags_ & OBJ_FLAG_EAGER) {
          info.AppendInput(op);
        }
      }
      for (auto op : outputs) {
        if (op->flags_ & OBJ_FLAG_EAGER) {
          info.AppendOutput(op);
        }
      }
      auto prof_name = oss.str();
      info.op_name = prof_name.c_str();
      info.op_fullname = info.op_name;
      msprof_helper.InitReportNode();
      msprof_helper.Update(target);
      kernel->Launch(i, stream);
      msprof_helper.ReportTask();
    }
  }
  return 0;
}

void Kernel::SetWsAlloc(WsAllocFunc ws_alloc, void *user_data) {
  ASSERT_KTYPE_SPLIT(kernel_->KType());
  static_cast<_SplitKernel *>(kernel_)->SetWsAlloc(ws_alloc, user_data);
}

void Kernel::CodeGen(const RelocEntry *reloc_table, size_t reloc_size) {
  ASSERT_KTYPE_SPLIT(kernel_->KType());
  static_cast<_SplitKernel *>(kernel_)->CodeGenR(reloc_table, reloc_size);
}

void Kernel::EagerClear() {
  auto kernel = static_cast<VKernelE *>(kernel_);
  kernel->Clear();
}

const char *Kernel::Dump() const {
  std::string &graph = kernel_->DumpGraph();
  return graph.c_str();
}

const char *Kernel::Das() const {
  std::string &das = kernel_->DisAssemble();
  return das.c_str();
}

NDStage *Kernel::NewStage(StageType type) {
  ASSERT(kernel_->KType() == kSchedule);
  auto kernel = static_cast<SchKernel *>(kernel_);
  NDStage *stage = nullptr;
  if (type == StageType::kVector) {
    stage = new VectorNode();
  } else if (type == StageType::kCube) {
    stage = new CubeNode();
  } else {
    stage = nullptr;  // TODO:
  }
  kernel->SetCurrent(stage);
  return stage;
}

Schedule &Kernel::GetSchedule() {
  ASSERT(kernel_->KType() == kSchedule);
  return static_cast<SchKernel *>(kernel_)->sch_;
}

NDDomain *Schedule::BlockDomain(NDDomain *parent) {
  auto dom = new ParallelNode();
  parent->Add(dom);
  return dom;
}

void Schedule::AddStage(NDDomain *dom, NDStage *stage) { dom->Add(stage); }

void Schedule::Normalize() { static_cast<SequenceNode *>(root_)->Normalize(); }

TileAxis *Schedule::Tiling(NDStage *stage) { return stage->Tiling(); }

TileAxis *Schedule::TilingV(NDStage *stage, int depth, uint64_t last_factor) {
  ASSERT(stage->type_ == kNodeVector);
  return static_cast<VectorNode *>(stage)->Tiling(depth, last_factor);
}

TileAxis *Schedule::TilingC(NDStage *stage, uint32_t m0, uint32_t k0, uint32_t n0, uint32_t swiz_dir,
                            uint32_t swiz_cnt) {
  ASSERT(stage->type_ == kNodeCube);
  return static_cast<CubeNode *>(stage)->Tiling(m0, k0, n0, swiz_dir, swiz_cnt);
}

void Schedule::Reorder(TileAxis **axises, size_t num) {
  auto stage = axises[0]->stage_;
  stage->Reorder(axises, num);
}

TileAxis *Schedule::Split(TileAxis *a, uint64_t stride) { return a->stage_->Split(a, stride); }

TileAxis *Schedule::View(TileAxis *a, uint64_t stride) { return a->stage_->View(a, stride); }

TileAxis *Schedule::Fuse(TileAxis *a1, TileAxis *a2) { return a1->stage_->Fuse(a1, a2); }

uint64_t Schedule::GetExtent(TileAxis *a) { return a->extent_; }

void Schedule::Parallel(TileAxis *a, NDDomain *dom, size_t block_num) {
  ASSERT(dom->type_ == kNodeParallel);
  static_cast<ParallelNode *>(dom)->Bind(a, block_num);
}

void Schedule::Pipeline(TileAxis *from, TileAxis *to) {
  auto set = from->stage_->AddPipeSet(from);
  to->stage_->AddPipeWait(to, set);
}

void SetDeterministic(bool enable) { g_system.deterministic_ = enable; }

void SetOnlineTuning(bool enable) {
  auto &sys = g_system;
  if (enable) {
    sys.online_tuner_ = new OnlineCubeTuner();
    sys.lazy_tuner_ = new LazyCubeTuner();
  } else {
    delete sys.online_tuner_;
    delete sys.lazy_tuner_;
    sys.online_tuner_ = nullptr;
    sys.lazy_tuner_ = nullptr;
  }
}
}  // namespace dvm
