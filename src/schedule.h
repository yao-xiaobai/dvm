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
  static constexpr uint32_t kFlagMix = 0x4u;

  uint32_t flags;
  uint32_t prog_num;
  uint64_t reserve_size;

  void Reset() {
    flags = 0;
    prog_num = 0;
    reserve_size = 0;
  }
};

struct CodeOut {
  Code *code{nullptr};
  uint64_t *prog_table;
  uint8_t *prog_code;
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
    int StageCodeGen(CodeOut &out);
    size_t max_thread_{0};
    bool broker_succ_{false};
  };
  _Kernel kernel_;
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
