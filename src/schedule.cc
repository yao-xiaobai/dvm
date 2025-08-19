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

#include "schedule.h"

namespace dvm {
void StageEncoder::Reset(Code *code, const CodeInfo &info) {
  aic_block_begin_ = 0;
  aiv_block_begin_ = 0;
  int target;
  constexpr uint32_t mix_flag = CodeInfo::kFlagAic | CodeInfo::kFlagAiv;
  if ((info.flags & mix_flag) == mix_flag) {
    target = Code::kTargetMix;
  } else if (info.flags & CodeInfo::kFlagAiv) {
    target = Code::kTargetVec;
  } else {
    target = Code::kTargetCube;
  }
  if (info.prog_num > 1) {
    PCodeEncoder::Reset(code, target, info.prog_num, info.reserve_size);
    return;
  }
  ASSERT(target != Code::kTargetMix);
  code->Alloc(Code::HeadSize() + info.reserve_size);
  code->target_ = target;
  code_ = code;
  prog_data_ = code->data_ + Code::HeadSize();
  aic_lookup_ = nullptr;
  aiv_lookup_ = nullptr;
  prog_entry_ = nullptr;
}

StageNode::~StageNode() {
  for (auto node : children_) {
    delete node;
  }
}

void StageNode::SetMaxThread(size_t max_thread) {}

int VectorNode::_Kernel::StageCodeGen(StageEncoder &encoder) {
  if (!broker_succ_) {
    delete stage_kernel_;
    return BrokerCodeGen(&stage_kernel_);
  }
  PrepareTiling();
  auto code_reserve = ReserveCodeSize();
  uint64_t core_limit = max_thread_ ? max_thread_ : g_system.CoreNum();
  auto prog_data = encoder.ProgData();
  uint64_t code_size = DoCodeGen(core_limit, prog_data, code_reserve) - prog_data;
  uint64_t block_num = CompactBlockDim(core_limit);
  encoder.CurCode()->Combine(code_, 0);
  auto prog = encoder.Append(Code::GenEntryV(tile_num_, block_num, code_size), code_size);
  encoder.AssignAiv(block_num, prog);
  return 0;
}

void VectorNode::AppendOp(NDObject *obj) { kernel_.Append(obj); }

void VectorNode::SetMaxThread(size_t max_thread) {
  kernel_.max_thread_ = max_thread;
}

void CubeNode::AppendOp(NDObject *obj) { gen_.Append(obj); }
void CubeNode::SetMaxThread(size_t max_thread) { gen_.SetMaxBlock(max_thread); }

namespace {
class NodeVisitor {
 public:
  NodeVisitor() = default;
  virtual ~NodeVisitor() = default;

  virtual void Visit(VectorNode *node) {}
  virtual void Visit(CubeNode *node) {}
  virtual void Visit(CodeNode *node) { Forward(node); }
  virtual void Visit(ParallelNode *node) { Forward(node); }
  virtual void Visit(SequenceNode *node) { Forward(node); }

 protected:
  void Forward(StageNode *parent) {
    for (auto node : parent->children_) {
      switch (node->type_) {
        case kNodeVector:
          Visit(static_cast<VectorNode *>(node));
          break;
        case kNodeCube:
          Visit(static_cast<CubeNode *>(node));
          break;
        case kNodeHccl:
          break;
        case kNodeCode:
          Visit(static_cast<CodeNode *>(node));
          break;
        case kNodeParallel:
          Visit(static_cast<ParallelNode *>(node));
          break;
        case kNodePipeline:
          break;
        case kNodeSequence:
          Visit(static_cast<SequenceNode *>(node));
          break;
        default:
          break;
      }
    }
  }
};

class NodeNormalizer : public NodeVisitor {
 public:
  void Visit(VectorNode *node) override {
    node->kernel_.DoNorm();
    ASSERT(info_ != nullptr);
    info_->reserve_size += node->kernel_.ReserveCodeSize();
    info_->prog_num++;
    info_->flags |= CodeInfo::kFlagAiv;
  }
  void Visit(CubeNode *node) override {
    node->gen_.Normalize();
    info_->reserve_size += node->gen_.CodeSize();
    info_->prog_num++;
    info_->flags |= CodeInfo::kFlagAic;
  }
  void Visit(CodeNode *node) override {
    node->info_.Reset();
    info_ = &node->info_;
    Forward(node);
  }
  void Visit(ParallelNode *node) override {
    info_->reserve_size += RoundUp(sizeof(uint64_t) * g_system.CoreNum(), 32ul);
    Forward(node);
  }
  using NodeVisitor::Visit;

 private:
  CodeInfo *info_{nullptr};
};

class NodeDumper : public NodeVisitor {
 public:
  NodeDumper(std::ostringstream &oss, const std::string &indent) : oss_(oss), indent_(indent) {}
  void Visit(VectorNode *node) override {
    node->kernel_.Dump(oss_, indent_);
    oss_ << std::endl;
  }
  void Visit(CubeNode *node) override {
    node->gen_.Dump(oss_, indent_);
    oss_ << std::endl;
  }
  void Visit(CodeNode *node) override {
    oss_ << indent_ << "[code]" << std::endl;
    indent_ += "  ";
    Forward(node);
    indent_.resize(indent_.size() - 2);
  }
  void Visit(ParallelNode *node) override {
    oss_ << indent_ << "[parallel]" << std::endl;
    indent_ += "  ";
    Forward(node);
    indent_.resize(indent_.size() - 2);
  }
  void Visit(SequenceNode *node) override {
    oss_ << indent_ << "[sequence]" << std::endl;
    indent_ += "  ";
    Forward(node);
    indent_.resize(indent_.size() - 2);
  }
  using NodeVisitor::Visit;

 private:
  std::ostringstream &oss_;
  std::string indent_;
};

class CodeInserter : public NodeVisitor {
 public:
  void Visit(SequenceNode *node) override {
    auto &children = node->children_;
    for (size_t i = 0; i < children.size(); ++i) {
      auto code = new CodeNode();
      code->Add(children[i]);
      code->parent_ = node;
      children[i] = code;
    }
  }
  using NodeVisitor::Visit;
};

class CodeGenerator : public NodeVisitor {
 public:
  explicit CodeGenerator(std::vector<Code *> &codes) : codes_(codes) {} 
  void Visit(VectorNode *node) override {
    node->kernel_.StageCodeGen(encoder_);
    SwapBind(node);
  }
  void Visit(CubeNode *node) override {
    auto &gen = node->gen_;
    gen.CodeGen(encoder_.ProgData());
    auto code_size = gen.CodeSize();
    auto prog = encoder_.Append(Code::GenEntryC(code_size), code_size);
    encoder_.AssignAic(gen.BlockDim(), prog);
    SwapBind(node);
  }
  void Visit(CodeNode *node) override {
    auto code = &node->code_;
    encoder_.Reset(code, node->info_);
    Forward(node);
    encoder_.Submit();
    codes_.push_back(code);
  }
  using NodeVisitor::Visit;

  uint64_t GetWsSize() const { return ws_size_; }

 private:
  void SwapBind(MetaNode *node) {
    auto code = encoder_.CurCode();
    for (auto op : node->swap_ops_) {
      if (op->obj_id_ == kStore) {
        auto offset = ws_size_;
        ws_size_ += op->Size();
        code->BindWorkspace(op->addr_, offset);
      } else {
        ASSERT(op->obj_id_ == kLoad);
        op->addr_.bind_list_ = code->bind_ops_;
        code->bind_ops_ = &op->addr_;
      }
    }
  }

  std::vector<Code *> &codes_;
  StageEncoder encoder_;
  uint64_t ws_size_{0};
};
}  // namespace

int SchKernel::_CodeWrap::LaunchWrap(void *workspace, void *stream) {
  for (auto code : kernel_->codes_) {
    code->RelocBinds(workspace);
    code->Launch(workspace, stream);
  }
  return 0;
}

bool SchKernel::_CodeWrap::DasWrap(std::ostringstream &oss) {
  for (auto code : kernel_->codes_) {
    code->DisAssemble(oss);
    oss << std::endl;
  }
  return false;
}

void SchKernel::Append(NDObject *obj) {
  if (obj->obj_id_ == kStore) {
    SetStore(obj->lhs_, obj);
  }
  SetStore(obj, nullptr);
  SetMetaNode(obj, current_);
  init_ops_.push_back(obj);
}

int SchKernel::Schedule() {
  auto exchange = [](NDObject *input, MetaNode *node) -> NDObject * {
    auto store = GetStore(input);
    if (store != nullptr) {
      auto it = std::find_if(node->swap_ops_.begin(), node->swap_ops_.end(),
                             [store](NDAccess *op) { return op->obj_id_ == kLoad && op->addr_.op == &store->addr_; });
      if (it != node->swap_ops_.end()) {
        return *it;
      }
    } else {
      auto in_node = GetMetaNode(input);
      store = new NDStore(input);
      SetStore(input, store);
      in_node->AppendOp(store);
      in_node->swap_ops_.push_back(store);
    }
    auto load = new NDLoad(&store->addr_, input->shape_ref_, input->type_id_);
    node->AppendOp(load);
    node->swap_ops_.push_back(load);
    return load;
  };
  for (auto op : init_ops_) {
    auto node = GetMetaNode(op);
    if (auto lhs = op->lhs_) {
      if (GetMetaNode(lhs) != node) {
        op->lhs_ = exchange(lhs, node);
      }
      if (auto rhs = op->rhs_) {
        if (GetMetaNode(rhs) != node) {
          op->rhs_ = exchange(rhs, node);
        }
        if (auto flex = static_cast<FlexOp *>(op); (op->flags_ & OBJ_FLAG_XHS) && GetMetaNode(flex->xhs_) != node) {
          flex->xhs_ = exchange(flex->xhs_, node);
        }
      }
    }
    node->AppendOp(op);
  }
  init_ops_.clear();
  // TODO: optimize, validate..
  CodeInserter().Visit(&root_);
  return 0;
}

uint64_t SchKernel::CodeGen() {
  NodeNormalizer().Visit(&root_);
  codes_.clear();
  CodeGenerator codegen(codes_);
  codegen.Visit(&root_);
  return codegen.GetWsSize();
}

void SchKernel::Dump(std::ostringstream &oss, const std::string &indent) { NodeDumper(oss, indent).Visit(&root_); }
}  // namespace dvm
