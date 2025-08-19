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

namespace dvm {
enum NodeType : int {
  kNodeVector = 0,
  kNodeCube,
  kNodeHccl,
  kNodeCode,
  kNodeParallel,
  kNodePipeline,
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

 protected:
  uint64_t aic_block_begin_{0};
  uint64_t aiv_block_begin_{0};
};

class StageNode {
 public:
  explicit StageNode(NodeType type) : type_(type) {}
  virtual ~StageNode();

  virtual void SetMaxThread(size_t max_thread);

  void Add(StageNode *node) {
    children_.push_back(node);
    node->parent_ = this;
  }
  void Insert(StageNode *pos, StageNode *node) {
    auto it = std::find(children_.begin(), children_.end(), pos);
    ASSERT(it != children_.end());
    children_.insert(it, node);
    node->parent_ = this;
  }
  void Replace(StageNode *pos, StageNode *node) {
    auto it = std::find(children_.begin(), children_.end(), pos);
    ASSERT(it != children_.end());
    *it = node;
    node->parent_ = this;
  }
  void Remove(StageNode *node) {
    auto it = std::find(children_.begin(), children_.end(), node);
    ASSERT(it != children_.end());
    children_.erase(it);
  }

  NodeType type_;
  StageNode *parent_{nullptr};
  std::vector<StageNode *> children_;
};

class MetaNode : public StageNode {
 public:
  explicit MetaNode(NodeType type) : StageNode(type) {}
  virtual void AppendOp(NDObject *obj) = 0;

  std::vector<NDAccess *> swap_ops_;
};

class VectorNode : public MetaNode {
 public:
  VectorNode() : MetaNode(kNodeVector) {}
  void AppendOp(NDObject *obj) override;
  void SetMaxThread(size_t max_thread) override;

  class _Kernel : public VKernelD {
   public:
    void DoNorm() { broker_succ_ = NormBuild(); }
    int StageCodeGen(StageEncoder &encoder);
    size_t max_thread_{0};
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
  void SetMaxBlock(uint64_t max_block) { max_block_ = max_block; }

  void CodeGen(uint8_t *code_ptr) {
    auto code = reinterpret_cast<vCubeOp *>(code_ptr);
    cube_->CodeGen(code, tuner_);
    if (max_block_) {
      cube_->block_dim_ = cube_->core_loop_ < max_block_ ? cube_->core_loop_ : max_block_;
    }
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
  uint64_t max_block_{0};
};

class CubeNode : public MetaNode {
 public:
  CubeNode() : MetaNode(kNodeCube) {}
  void AppendOp(NDObject *obj) override;
  void SetMaxThread(size_t max_thread) override;
  CubeGen gen_;
};

class CodeNode : public StageNode {
 public:
  CodeNode() : StageNode(kNodeCode) {}
  Code code_;
  CodeInfo info_;
};

template <NodeType node_type>
class GeneralNode : public StageNode {
 public:
  GeneralNode() : StageNode(node_type) {}
};
using ParallelNode = GeneralNode<kNodeParallel>;
using SequenceNode = GeneralNode<kNodeSequence>;

class SchKernel : public VKernel {
 public:
  SchKernel() : VKernel(kSchStage), wrap_(this) { code_.InsertWrap(&wrap_); }

  void Append(NDObject *obj) override;
  uint64_t CodeGen() override;
  void Dump(std::ostringstream &oss, const std::string &indent) override;

  void SetCurrent(MetaNode *node) { current_ = node; }
  int Schedule();

  static void SetMetaNode(NDObject *op, MetaNode *node) { op->insn_ = reinterpret_cast<uint64_t *>(node); }
  static MetaNode *GetMetaNode(NDObject *op) { return reinterpret_cast<MetaNode *>(op->insn_); }
  static void SetStore(NDObject *op, NDObject *store) { op->tail_insn_ = reinterpret_cast<uint64_t *>(store); }
  static NDAccess *GetStore(NDObject *op) { return reinterpret_cast<NDAccess *>(op->tail_insn_); }

  SequenceNode root_;

 protected:
  class _CodeWrap : public CodeWrap {
   public:
    explicit _CodeWrap(SchKernel *k) : kernel_(k) {}
    int LaunchWrap(void *workspace, void *stream) override;
    bool DasWrap(std::ostringstream &oss) override;
   private:
    SchKernel *kernel_;
  };

  _CodeWrap wrap_;
  std::vector<Code *> codes_;
  MetaNode *current_{nullptr};
  std::vector<NDObject *> init_ops_;
};
}  // namespace dvm
#endif // _DVM_SCHEDULE_H_
