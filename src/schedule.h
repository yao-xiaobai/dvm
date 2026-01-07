/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef _DVM_SCHEDULE_H_
#define _DVM_SCHEDULE_H_

#include "kernel.h"
#include "tuning.h"

namespace dvm {
enum NodeType : int {
  kNodeVector = 0,
  kNodeCube,
  kNodeHccl,
  kNodeParallel,
  kNodeSequence,
  kNodeEnd,
};

struct CodeInfo {
  static constexpr uint32_t kFlagAiv = 0x1u;
  static constexpr uint32_t kFlagAic = 0x2u;

  uint32_t flags;
  uint32_t prog_num;
  uint64_t reserve_size;

  void Reset() {
    flags = 0;
    prog_num = 0;
    reserve_size = 0;
  }
};

class StageEncoder : public PCodeEncoder {
 public:
  void Reset(Code *code, const CodeInfo &info);
  uint64_t *Append(uint64_t entry, uint64_t code_size) {
    if (prog_entry_) {
      return PCodeEncoder::Append(entry, code_size);
    }
    code_->UpdateHead(entry);
    prog_data_ += code_size;
    return nullptr;
  }
  void AssignAic(uint64_t block_num, uint64_t *prog) {
    if (prog) {
      PCodeEncoder::AssignAic(aic_block_begin_, block_num, prog);
    }
    aic_block_begin_ += block_num;
  }
  void AssignAiv(uint64_t block_num, uint64_t *prog) {
    if (prog) {
      PCodeEncoder::AssignAiv(aiv_block_begin_, block_num, prog);
    }
    aiv_block_begin_ += block_num;
  }
  void Submit() {
    uint64_t block_num =
      code_->target_ == Code::kTargetVec ? aiv_block_begin_ : std::max(aic_block_begin_, (aiv_block_begin_ + 1) / 2);
    PCodeEncoder::Submit(block_num);
  }
  Code *CurCode() const { return code_; }
  uint64_t ws_size_{0};
  uint64_t uid_{0};

 protected:
  uint64_t aic_block_begin_{0};
  uint64_t aiv_block_begin_{0};
};

class TileAxis {
 public:
  enum Type {
    kLoop = 0,
    kParallel,
    kView,
  };

  TileAxis() = default;
  TileAxis(NDStage *stage, uint64_t extent, uint64_t stride) : stage_(stage), extent_(extent), stride_(stride) {}

  Type type_{kLoop};
  NDStage *stage_;
  uint64_t extent_;
  uint64_t stride_;
  TileAxis *next_{nullptr};
};

class NDNode {
 public:
  explicit NDNode(NodeType type) : type_(type) {}
  virtual ~NDNode();

  NodeType type_;
  NDNode *parent_{nullptr};
};

class NDDomain : public NDNode {
 public:
  explicit NDDomain(NodeType type) : NDNode(type) {}
  ~NDDomain() override;

  void Add(NDNode *node) {
    children_.push_back(node);
    node->parent_ = this;
  }

  std::vector<NDNode *> children_;
};

class NDStage : public NDNode {
 public:
  struct PipeSet {
    PipeSet(TileAxis *a) : axis(a) {}
    TileAxis *axis;
    uint64_t prod_num{0};
    RelocAddr addr;
  };
  struct PipeWait {
    PipeWait(TileAxis *a, PipeSet *s) : axis(a), set(s) {}
    TileAxis *axis;
    PipeSet *set;
    RelocAddr addr;
  };

  explicit NDStage(NodeType type) : NDNode(type) {}
  ~NDStage() override;

  virtual void AppendOp(NDObject *obj) = 0;
  virtual TileAxis *Tiling() = 0;

  void Reorder(TileAxis **axises, size_t num);
  TileAxis *Fuse(TileAxis *a1, TileAxis *a2);
  TileAxis *Split(TileAxis *axis, uint64_t stride);
  TileAxis *View(TileAxis *axis, uint64_t stride);

  PipeSet *AddPipeSet(TileAxis *a) {
    ASSERT(pipe_set_ == nullptr || pipe_set_->axis == a);
    if (pipe_set_ == nullptr) {
      pipe_set_ = new PipeSet(a);
    }
    return pipe_set_;
  }
  void AddPipeWait(TileAxis *a, PipeSet *s) {
    ASSERT(pipe_wait_ == nullptr);
    pipe_wait_ = new PipeWait(a, s);
  }

  std::vector<NDAccess *> swap_ops_;
  TileAxis *axis_{nullptr};
  PipeSet *pipe_set_{nullptr};
  PipeWait *pipe_wait_{nullptr};
  uint64_t block_num_{0};
};

class VectorNode : public NDStage {
 public:
  VectorNode() : NDStage(kNodeVector) {}
  void AppendOp(NDObject *obj) override;

  TileAxis *Tiling() override;
  TileAxis *Tiling(int depth, uint64_t last_factor);
  int CodeGen(StageEncoder &encoder) { return kernel_.StageCodeGen(this, encoder); }

  class _Kernel : public VKernelD {
   public:
    void DoNorm() { broker_succ_ = NormBuild(); }
    int StageCodeGen(VectorNode *node, StageEncoder &encoder);
    bool broker_succ_{false};
  };
  _Kernel kernel_;
};

class CubeGen {
 public:
  CubeGen() = default;
  ~CubeGen() {
    delete cube_->lhs_;
    delete cube_->rhs_;
    delete cube_->output_;
    delete cube_->bias_;
    if (cube_->GetObjectType() == kGmmOp) {
      delete static_cast<GmmOp *>(cube_)->group_list_;
    }
    delete cube_;
  }
  void Append(NDObject *obj) {
    if (obj->IsCube()) {
      cube_ = static_cast<CubeOp *>(obj);
    } else if (obj->IsStore()) {
      ASSERT(obj->lhs_ == cube_);
      cube_->output_ = static_cast<NDAccess *>(obj);
    }
  }
  void Normalize() {
    std::vector<NDObject *> run_ops;
    cube_->lhs_->Normalize(run_ops);
    cube_->rhs_->Normalize(run_ops);
    cube_->NormalizeCube();
    cube_->output_->Normalize(run_ops);
  }

  void SetTuner(CubeTuner *tuner) { tuner_ = tuner; }

  void CodeGen(uint8_t *code_ptr) {
    auto code = reinterpret_cast<vCubeOp *>(code_ptr);
    cube_->CodeGen(code, tuner_);
    static_cast<NDAccess *>(cube_->lhs_)->addr_.Update(&code->gm_a);
    static_cast<NDAccess *>(cube_->rhs_)->addr_.Update(&code->gm_b);
    if (code->flags & V_CUBE_FLAG_WITH_BIAS) {
      static_cast<NDAccess *>(cube_->bias_)->addr_.Update(&code->gm_bias);
    }
    if (code->flags & V_CUBE_FLAG_GROUPED_LIST) {
      static_cast<NDAccess *>(static_cast<GmmOp *>(cube_)->group_list_)->addr_.Update(&code->gm_group_list);
    }
    cube_->output_->addr_.Update(&code->gm_c);
  }
  uint64_t BlockDim() const { return cube_->block_dim_; }
  uint64_t CodeSize() const { return sizeof(vCubeOp); }

  void Dump(std::ostringstream &oss, const std::string &indent) {
    oss << indent << "Cube() {}";
  }

  CubeOp *cube_{nullptr};
  CubeTuner *tuner_{nullptr};
};

class CubeNode : public NDStage {
 public:
  CubeNode() : NDStage(kNodeCube), tuner_(this) {}
  void AppendOp(NDObject *obj) override;

  TileAxis *Tiling() override;
  TileAxis *Tiling(uint32_t m0, uint32_t k0, uint32_t n0, uint32_t swiz_dir, uint32_t swiz_cnt);

  class _Tuner : public CubeTuner {
   public:
    _Tuner(CubeNode *node) : CubeTuner(kUnknownTuner), node_(node) {}
    void GenTile(CubeOp *op, vCubeOp *code) override;
    uint32_t m0_, k0_, n0_, swizzle_;
    uint32_t core_loop_;
    CubeNode *node_;
  };
  CubeGen gen_;
  _Tuner tuner_;
};

class ParallelNode : public NDDomain {
 public:
  ParallelNode() : NDDomain(kNodeParallel) {}
  void Bind(TileAxis *axis, size_t block_num);
  Code code_;
  CodeInfo info_;
};

class SequenceNode : public NDDomain {
 public:
  SequenceNode() : NDDomain(kNodeSequence) {}
  void Normalize();
  std::vector<NDObject *> init_ops_;
};

class SchKernel : public VKernel {
 public:
  SchKernel() : VKernel(kSchedule_), sch_(&root_), wrap_(this) { code_.InsertWrap(&wrap_); }

  void Append(NDObject *obj) override;
  uint64_t CodeGen() override;
  void Dump(std::ostringstream &oss, const std::string &indent) override;

  void SetCurrent(NDStage *node) { current_ = node; }

  static void SetMetaNode(NDObject *op, NDStage *node) { op->insn_ = reinterpret_cast<uint64_t *>(node); }
  static NDStage *GetMetaNode(NDObject *op) { return reinterpret_cast<NDStage *>(op->insn_); }
  static void SetStore(NDObject *op, NDObject *store) { op->tail_insn_ = reinterpret_cast<uint64_t *>(store); }
  static NDAccess *GetStore(NDObject *op) { return reinterpret_cast<NDAccess *>(op->tail_insn_); }

  Schedule sch_;
  SequenceNode root_;

 protected:
  class _CodeWrap : public CodeWrap {
   public:
    explicit _CodeWrap(SchKernel *k) : kernel_(k) {}
    int LaunchWrap(void *workspace, void *stream) override;
    void DasWrap(std::ostringstream &oss) override;
   private:
    SchKernel *kernel_;
  };

  _CodeWrap wrap_;
  std::vector<Code *> codes_;
  NDStage *current_{nullptr};
};
}  // namespace dvm
#endif // _DVM_SCHEDULE_H_
