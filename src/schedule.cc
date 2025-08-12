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
StageNode::~StageNode() {
  for (auto node : children_) {
    delete node;
  }
}

void StageNode::SetMaxThread(size_t max_thread) {}

int VectorNode::_Kernel::StageCodeGen(CodeOut &out) {
  if (!broker_succ_) {
    delete stage_kernel_;
    return BrokerCodeGen(&stage_kernel_);
  }
  PrepareTiling();
  auto code_reserve = ReserveCodeSize();
  uint64_t core_limit = max_thread_ ? max_thread_ : g_system.CoreNum();
  uint64_t code_size = DoCodeGen(core_limit, out.prog_code, code_reserve) - out.prog_code;
  code_.block_dim_ = CompactBlockDim(core_limit);
  out.code->Combine(code_, 0);
  out.code->block_dim_ += code_.block_dim_;
  if (out.prog_table) {
    uint64_t new_offset = VKernelP::UpdateSummary(this, out.prog_code - out.code->data_, code_size, out.prog_table);
    out.prog_code = out.code->data_ + new_offset;
  } else {
    out.code->data_size_ = code_size + Code::HeadSize();
    out.code->UpdateV(tile_num_);
  }
  return 0;
}

void VectorNode::AppendOp(NDObject *obj) { kernel_.Append(obj); }

void VectorNode::SetMaxThread(size_t max_thread) {
  kernel_.max_thread_ = max_thread;
}

namespace {
class NodeVisitor {
 public:
  NodeVisitor() = default;
  virtual ~NodeVisitor() = default;

  virtual void Visit(VectorNode *node) {}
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
    node->kernel_.StageCodeGen(out_);
    for (auto op : node->swap_ops_) {
      if (op->obj_id_ == kStore) {
        auto offset = ws_size_;
        ws_size_ += op->Size();
        out_.code->BindWorkspace(op->addr_, offset);
      } else {
        ASSERT(op->obj_id_ == kLoad);
        op->addr_.bind_list_ = out_.code->bind_ops_;
        out_.code->bind_ops_ = &op->addr_;
      }
    }
  }
  void Visit(CodeNode *node) override {
    CodeInfo &info = node->info_;
    auto &code = node->code_;
    code.Alloc(info.reserve_size);
    codes_.push_back(&code);
    out_.code = &code;
    if (info.prog_num > 1) {
      out_.prog_table = reinterpret_cast<uint64_t *>(code.data_ + Code::HeadSize());
      auto table_size = RoundUp(g_system.CoreNum() * sizeof(uint64_t), 32ul);
      out_.prog_code = code.data_ + Code::HeadSize() + table_size;
      Forward(node);
      code.data_size_ = out_.prog_code - code.data_;
      code.UpdateVP(); // TODO: unify kernels
    } else {
      out_.prog_table = nullptr;
      out_.prog_code = code.data_ + Code::HeadSize();
      Forward(node);
    }
  }
  using NodeVisitor::Visit;

  uint64_t GetWsSize() const { return ws_size_; }

 private:
  std::vector<Code *> &codes_;
  CodeOut out_;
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
