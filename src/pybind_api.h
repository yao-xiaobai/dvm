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

#ifndef _DVM_PYBIND_API_H_
#define _DVM_PYBIND_API_H_
#include <vector>
#include "pybind11/pybind11.h"
#include "code.h"
#include "dvm.h"

namespace dvm {
namespace py = pybind11;
class NDObjectPy {
 public:
  explicit NDObjectPy(NDObject *obj) : obj_(obj) {}
  py::object GetShape() {
    py::tuple out(obj_->shape_ref_->size);
    for (size_t i = 0; i < obj_->shape_ref_->size; ++i) {
      out[i] = py::cast(obj_->shape_ref_->data[i]);
    }
    return out;
  }
  std::string GetDType() const;
  NDObject *Get() const { return obj_; }

 private:
  NDObject *obj_;
};

struct NDSymInt {
  NDSymInt(int64_t data) : data_(data) {}
  int64_t data_;
};

struct NDSymFloat {
  NDSymFloat(float data) : data_(data) {}
  float data_;
};

class ShapeRefPy {
 public:
  ShapeRefPy() { shape_ref_ = new ShapeRef(shape_); }
  explicit ShapeRefPy(const std::vector<int64_t> &shape) : shape_(shape) { shape_ref_ = new ShapeRef(shape_); }
  ~ShapeRefPy() { delete shape_ref_; }
  void Update(const py::object &shape);
  ShapeRef *Get() const { return shape_ref_; }

  py::object GetShape() {
    py::tuple out(shape_.size());
    for (size_t i = 0; i < shape_.size(); ++i) {
      out[i] = py::cast(shape_[i]);
    }
    return out;
  }

 private:
  ShapeRef *shape_ref_;
  std::vector<int64_t> shape_;
};

class PyKernelBuilder : public Kernel {
 public:
  static constexpr int kExtStages = kKernelTypelEnd + 1;
  static constexpr int kExtHccl = kKernelTypelEnd + 2;
  static constexpr int kExtCommPipe = kKernelTypelEnd + 3;
  void Reset(int type);
  void StageSwitch(int type);
  NDObject *StageLoad(NDObject *stage_store);
  NDObject *StageStore(NDObject *input);
  bool IsSplit() const { return real_ktype_ >= kStaticSplit && real_ktype_ <= kEagerSplitW; }
  bool IsDynShape() const {
    return real_ktype_ == kDynShape || real_ktype_ == kDynMix || real_ktype_ == kDynSpec || real_ktype_ == kDynSplit ||
           real_ktype_ == kDynSplitW;
  }

  int real_ktype_{0};
};

class KernelRunner;
class KernelPy {
 public:
  using NDOpPyPtr = std::shared_ptr<NDObjectPy>;
  using NDSymIntPtr = std::shared_ptr<NDSymInt>;
  using NDSymFloatPtr = std::shared_ptr<NDSymFloat>;
  using ShapeRefPyPtr = std::shared_ptr<ShapeRefPy>;
  friend class ShapeRefPy;

  KernelPy(const std::string &ker_type, const std::string &run_type, int dev_id);
  ~KernelPy();

  py::object Load(const py::object &shape, const std::string &type);
  py::object ViewLoad(const py::object &shape, const py::object &stride, int64_t offset, const std::string &type);
  py::object SliceLoad(const py::object &shape, const py::object &start, const py::object &size,
                       const std::string &type);
  py::object StridedSliceLoad(const py::object &shape, const py::object &start, const py::object &end,
                              const py::object &step, const std::string &type);
  py::object MultiLoad(const py::object &shape, const std::string &type);
  py::object Store(const py::object &obj);
  py::object PadStore(const py::object &obj, int64_t pad_shape);
  void SetStoreInplace(const py::object &store);
  template <UnaryOpType op_type>
  py::object Unary(const py::object &input);
  template <BinaryOpType op_type>
  py::object Binary(const py::object &lhs, const py::object &rhs);
  py::object Broadcast(const py::object &input, const py::object &shape, const std::string &dtype, bool dummy_load);
  py::object Reshape(const py::object &input, const py::object &shape);
  py::object Cast(const py::object &input, const std::string &type);
  template <ReduceOpType op_type>
  py::object Reduce(const py::object &input, const py::object &dims, bool keepdims);
  py::object Select(const py::object &cond, const py::object &lhs, const py::object &rhs);
  py::object ElementAny(const py::object &input);
  py::object Copy(const py::object &input);
  py::object OneHot(const py::object &indices, int depth, int axis, const py::object &on_value,
                    const py::object &off_value, const std::string &dtype);
  py::object AllReduce(const std::string &type, const py::object &input);
  py::object AllGather(const py::object &input);
  py::object AllGatherV2(const py::object &input);
  py::object ReduceScatter(const py::object &input);
  py::object MatMul(const py::object &lhs, const py::object &rhs, bool trans_a, bool trans_b, const py::object &bias);
  py::object GroupedMatMul(const py::object &lhs, const py::object &rhs, bool trans_a, bool trans_b,
                           const py::object &bias, const py::object &group_list, int64_t group_type,
                           int64_t group_list_type);
  py::object ConvertToBF16(const py::object &input);
  py::object ConvertFromBF16(const py::object &input);
  py::object MakeFloatScalar();
  py::object MakeIntScalar();
  void ParallelNext();
  void SpecNext() { kernel_.SpecNext(); }

  void StageSwitch(const std::string &ker_type);
  py::object StageLoad(const py::object &store);
  py::object StageStore(const py::object &input);

  py::object NewStage(const std::string &name);
  py::object GetSchedule();

  void Reset();

  void Input(const py::object &load, const py::object &array);
  py::object Output(const py::object &store);
  void ClearStoreMemory(const py::object &store);
  void Tile(int start, int end, int64_t num, int64_t factor);
  void CodeGen(const py::object &pass_names);
  void Run();

  void DryRun(int core_idx, bool cube_core);
  py::object DisAssemble();
  py::object DumpGraph();
  py::object Perf();
  py::object Msprof(const std::string &path, int64_t test_num);

  static void SetDeterm(bool enable) { SetDeterministic(enable); }
  static void SetTuning(bool enable) { SetOnlineTuning(enable); }
  static void SetCubeStoreType(int type) { g_system.SetCubeStoreType((CubeStoreType)type); }

  static void InitComm(int rank_id, int rank_size, const std::string &comm_type);
  static void Fork(int size, const std::string &comm_type);
  static void Join();
  static void Barrier();
  static int RankId();
  static int RankSize();

  static std::string Arch() {
    static const char *soc_names[] = {"AscendC220"};
    return soc_names[g_system.Arch()];
  }
  static int CoreNum() { return g_system.CoreNum(); }
  static std::string SocName() {
    static const char *soc_names[] = {"Ascend910B1", "Ascend910B2", "Ascend910B3", "Ascend910B4", "Unknow"};
    return soc_names[g_system.SocName()];
  }

  struct LoadInfo {
    NDObject *op;
    void *dev{nullptr};
    std::vector<int64_t> shape;
  };

  struct StoreInfo {
    NDObject *op;
    void *host{nullptr};
    void *dev{nullptr};
    size_t size{0};
    bool clear_mem{false};
  };

 protected:
  ShapeRef *GetShapeRef(const py::object &shape);
  void PrepareIO();

  PyKernelBuilder kernel_;
  std::vector<std::vector<int64_t>> shape_vec_;
  std::vector<ShapeRef *> shape_;
  std::vector<LoadInfo> loads_;
  std::vector<StoreInfo> stores_;
  std::vector<std::vector<float>> f32s_;      // store f32 converted from bf16
  std::vector<std::vector<uint16_t>> bf16s_;  // store bf16 converted from f32
  std::vector<NDSymIntPtr> scalars_;

  void *workspace_{nullptr};
  KernelRunner *runner_;
};

class HandlePy {
 public:
  explicit HandlePy(void *p) : handle_(p) {}
  ~HandlePy() = default;
  template <typename T>
  T *As() const {
    return static_cast<T *>(handle_);
  }

 private:
  void *handle_;
};

class SchedulePy {
 public:
  explicit SchedulePy(Schedule &sch) : sch_(sch) {}
  ~SchedulePy() = default;

  py::object BlockDomain(const py::object &parent) {
    return ToPy(sch_.BlockDomain(parent.is_none() ? sch_.RootDomain() : FromPy<NDDomain>(parent)));
  }
  void AddStage(const py::object &dom, const py::object &stage) {
    sch_.AddStage(FromPy<NDDomain>(dom), FromPy<NDStage>(stage));
  }
  void Normalize() { sch_.Normalize(); }

  py::object Tiling(const py::object &stage) { return ToPy(sch_.Tiling(FromPy<NDStage>(stage))); }
  py::object TilingV(const py::object &stage, int depth, uint64_t last_factor) {
    return ToPy(sch_.TilingV(FromPy<NDStage>(stage), depth, last_factor));
  }
  py::object TilingC(const py::object &stage, uint32_t m0, uint32_t k0, uint32_t n0, uint32_t swiz_dir,
                     uint32_t swiz_cnt) {
    return ToPy(sch_.TilingC(FromPy<NDStage>(stage), m0, k0, n0, swiz_dir, swiz_cnt));
  }

  void Reorder(const py::list &all_axis);
  py::object Split(const py::object &axis, uint64_t stride) { return ToPy(sch_.Split(FromPy<TileAxis>(axis), stride)); }
  py::object View(const py::object &axis, uint64_t stride) { return ToPy(sch_.View(FromPy<TileAxis>(axis), stride)); }
  py::object Fuse(const py::object &a1, const py::object &a2) {
    return ToPy(sch_.Fuse(FromPy<TileAxis>(a1), FromPy<TileAxis>(a2)));
  }
  uint64_t GetExtent(const py::object &axis) { return sch_.GetExtent(FromPy<TileAxis>(axis)); }

  void Parallel(const py::object &axis, const py::object &dom, uint64_t block_num) {
    sch_.Parallel(FromPy<TileAxis>(axis), FromPy<NDDomain>(dom), block_num);
  }
  void Pipeline(const py::object &from, const py::object &to) {
    sch_.Pipeline(FromPy<TileAxis>(from), FromPy<TileAxis>(to));
  }

  static py::object ToPy(void *p) { return py::cast(std::make_shared<HandlePy>(p)); }
  template <typename T>
  static T *FromPy(const py::object &x) {
    return x.cast<std::shared_ptr<HandlePy>>()->As<T>();
  }

 private:
  Schedule &sch_;
};
}  // namespace dvm
#endif  // _DVM_PYBIND_API_H_
