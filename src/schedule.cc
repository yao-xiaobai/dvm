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
  static uint64_t uid_gen = 0;
  uid_ = uid_gen++;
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

NDNode::~NDNode() {}

NDDomain::~NDDomain() {
  for (auto node : children_) {
    delete node;
  }
}

NDStage::~NDStage() {
  auto a = axis_;
  while (a) {
    auto d = a;
    a = a->next_;
    delete d;
  }
  delete pipe_set_;
  delete pipe_wait_;
}

void NDStage::Reorder(TileAxis **axises, size_t num) {
  axis_ = axises[0];
  auto prev = axis_;
  for (size_t i = 1; i < num; ++i) {
    prev->next_ = axises[i];
    prev = axises[i];
  }
  prev->next_ = nullptr;
}

TileAxis *NDStage::Fuse(TileAxis *a1, TileAxis *a2) {
  if (a1->next_ != a2 && a2->extent_ * a2->stride_ != a1->stride_) {
    return nullptr;
  }
  a1->next_ = a2->next_;
  a1->stride_ = a2->stride_;
  a1->extent_ *= a2->extent_;
  delete a2;
  return a1;
}

TileAxis *NDStage::Split(TileAxis *axis, uint64_t stride) {
  auto new_axis = new TileAxis(this, stride, axis->stride_);
  axis->extent_ = CeilDiv(axis->extent_, stride);
  axis->stride_ *= stride;
  new_axis->next_ = axis->next_;
  axis->next_ = new_axis;
  return new_axis;
}

TileAxis *NDStage::View(TileAxis *axis, uint64_t stride) {
  auto new_axis = new TileAxis(this, CeilDiv(axis->extent_, stride), stride * axis->stride_);
  new_axis->type_ = TileAxis::kView;
  new_axis->next_ = axis->next_;
  axis->next_ = new_axis;
  return new_axis;
}

int VectorNode::_Kernel::StageCodeGen(VectorNode *node, StageEncoder &encoder) {
  if (!broker_succ_) {
    delete stage_kernel_;
    return BrokerCodeGen(&stage_kernel_);
  }
  TileAxis *block_axis = nullptr;
  TileAxis *loop_axis = nullptr;
  int coord_num = 0;
  for (auto a = node->axis_; a; a = a->next_) {
    if (a->type_ == TileAxis::kLoop) {
      coord_num++;
      loop_axis = a;
    } else if (a->type_ == TileAxis::kParallel) {
      block_axis = a;
    }
  }
  PrepareTiling();
  auto code_reserve = ReserveCodeSize();
  auto prog_data = encoder.ProgData();
  uint64_t block_num = node->block_num_;
  auto prog_end = DoCodeGen(block_num, prog_data, code_reserve);
  encoder.CurCode()->Combine(code_, 0);
  uint64_t entry, code_size;
  if (coord_num <= 1 && node->axis_ == block_axis && !node->pipe_set_ && !node->pipe_wait_) {
    block_num = CompactBlockDim(block_num);
    code_size = prog_end - prog_data;
    entry = Code::GenEntryV(tile_num_, block_num, code_size);
  } else {
    bcodeptr_t visit_pc = reinterpret_cast<bcodeptr_t>(prog_end);
    auto code = encoder.CurCode();
    uint64_t entry_visit = V_VISIT_REORDER;
    if (auto set = node->pipe_set_) {
      vVisitPipeSet op;
      op.idx = 0;
      op.visit_id = g_system.g_visit_func_offset_[node->pipe_wait_ ? V_VISIT_PIPE_WAIT : V_VISIT_REORDER];
      op.step = set->axis->stride_ / (block_num * loop_axis->extent_);
      op.gm = 0;
      op.uid = encoder.uid_;
      set->addr.Update(visit_pc + vVisitPipeSet::RELOC_OFFSET);
      code->BindWorkspace(set->addr, encoder.ws_size_);
      encoder.ws_size_ += block_num * CACHE_LINE_SIZE;
      visit_pc += vVisitPipeSet::Encode(visit_pc, op);
      set->prod_num = block_num;
      entry_visit = V_VISIT_PIPE_SET;
    }
    if (auto wait = node->pipe_wait_) {
      vVisitPipeWait op;
      op.idx = 0;
      op.visit_id = g_system.g_visit_func_offset_[V_VISIT_REORDER];
      op.step = wait->axis->stride_ / (block_num * loop_axis->extent_);
      op.prod_num = wait->set->prod_num;
      op.gm = 0;
      op.uid = encoder.uid_;
      wait->addr.Update(visit_pc + vVisitPipeWait::RELOC_OFFSET);
      code->BindOpFast(wait->addr, wait->set->addr);
      visit_pc += vVisitPipeWait::Encode(visit_pc, op);
      if (entry_visit == V_VISIT_REORDER) entry_visit = V_VISIT_PIPE_WAIT;
    }
    coord_num--;
    vVisitReorder visit;
    visit.wave_block = 0;
    visit.wave_tidx = 0;
    visit.parallel_stride = block_axis->stride_;
    visit.parallel_extent = block_axis->extent_;
    visit.coord_num = coord_num;
    visit.loop_num = loop_axis->extent_;
    visit.loop_tail = visit.loop_num;
    visit.loop_stride = loop_axis->stride_;
    uint64_t visit_size = vVisitReorder::Encode(visit_pc, visit);
    for (auto a = node->axis_; a; a = a->next_) {
      if (a->type_ == TileAxis::kLoop && a != loop_axis) {
        vVisitReorder::EncodeCoord(visit_pc, --coord_num, a->stride_, a->extent_);
      }
    }
    visit_pc += visit_size;
    uint64_t visit_offset = (prog_end - prog_data) / sizeof(uint64_t);
    code_size = reinterpret_cast<uint8_t *>(visit_pc) - prog_data;
    entry = Code::GenEntryVE(entry_visit, visit_offset, code_size);
  }
  auto prog = encoder.Append(entry, code_size);
  encoder.AssignAiv(block_num, prog);
  return 0;
}

TileAxis *VectorNode::Tiling() { return nullptr; }

TileAxis *VectorNode::Tiling(int depth, uint64_t last_factor) {
  auto &dims = kernel_.dom_->nd_.dims();
  int size = dims.size();
  int last = size - depth;
  int64_t last_npart = dims[last] / last_factor;
  int64_t extent = last_npart;
  for (int d = size - 1; d > last; --d) {
    kernel_.SetTile(d, d, dims[d], 1);
    extent *= dims[d];
  }
  kernel_.SetTile(last, last, last_npart, last_factor);
  axis_ = new TileAxis(this, extent, 1);
  return axis_;
}

void VectorNode::AppendOp(NDObject *obj) { kernel_.Append(obj); }

void CubeNode::_Tuner::GenTile(CubeOp *op, vCubeOp *code) {
  op->m0_ = code->m0 = m0_;
  op->k0_ = code->k0 = k0_;
  op->n0_ = code->n0 = n0_;
  code->swizzle = swizzle_;
  op->core_loop_ = core_loop_;
  op->block_dim_ = node_->block_num_;
}

void CubeNode::AppendOp(NDObject *obj) { gen_.Append(obj); }

TileAxis *CubeNode::Tiling() { return nullptr; }

TileAxis *CubeNode::Tiling(uint32_t m0, uint32_t k0, uint32_t n0, uint32_t swiz_dir, uint32_t swiz_cnt) {
  tuner_.m0_ = m0;
  tuner_.k0_ = k0;
  tuner_.n0_ = n0;
  tuner_.swizzle_ = vCubeOp::SwizzleEncode(swiz_dir, swiz_cnt);
  auto op = gen_.cube_;
  uint64_t core_loop = CeilDiv<uint64_t>(op->m_real_, m0) * CeilDiv<uint64_t>(op->n_real_, n0);
  auto &nd = op->nd_;
  if (nd.size() > 2) {
    core_loop *= nd[2];
    if (nd.size() > 3) {
      core_loop *= nd[3];
    }
  }
  tuner_.core_loop_ = core_loop;
  axis_ = new TileAxis(this, core_loop, 1);
  gen_.SetTuner(&tuner_);
  return axis_;
}

void ParallelNode::Bind(TileAxis *axis, size_t block_num) {
  axis->type_ = TileAxis::kParallel;
  axis->stage_->block_num_ = block_num;
}

namespace {
class NodeVisitor {
 public:
  NodeVisitor() = default;
  virtual ~NodeVisitor() = default;

  virtual void Visit(VectorNode *node) {}
  virtual void Visit(CubeNode *node) {}
  virtual void Visit(ParallelNode *node) { Forward(node); }
  virtual void Visit(SequenceNode *node) { Forward(node); }

 protected:
  void Forward(NDDomain *parent) {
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
        case kNodeParallel:
          Visit(static_cast<ParallelNode *>(node));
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
    info_->reserve_size += sizeof(vPipeCubeOp);
    info_->prog_num++;
    info_->flags |= CodeInfo::kFlagAic;
  }
  void Visit(ParallelNode *node) override {
    node->info_.Reset();
    info_ = &node->info_;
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

class CodeGenerator : public NodeVisitor {
 public:
  explicit CodeGenerator(std::vector<Code *> &codes) : codes_(codes) {} 
  void Visit(VectorNode *node) override {
    node->CodeGen(encoder_);
    SwapBind(node);
  }
  void Visit(CubeNode *node) override {
    auto &gen = node->gen_;
    auto data = encoder_.ProgData();
    gen.CodeGen(data);
    if (node->pipe_set_ || node->pipe_wait_) {
      auto op = reinterpret_cast<vPipeCubeOp *>(data);
      auto code = encoder_.CurCode();
      op->base.flags |= V_CUBE_FLAG_PIPELINE;
      uint64_t set_step = 0;
      if (auto set = node->pipe_set_) {
        op->set_gm = 0;
        set->addr.Update(&op->set_gm);
        code->BindWorkspace(set->addr, encoder_.ws_size_);
        encoder_.ws_size_ += node->block_num_ * CACHE_LINE_SIZE;
        set->prod_num = node->block_num_;
        set_step = set->axis->stride_;
      }
      uint64_t wait_step = 0;
      uint64_t wait_prod_num = 0;
      if (auto wait = node->pipe_wait_) {
        op->wait_gm = 0;
        wait->addr.Update(&op->wait_gm);
        code->BindOpFast(wait->addr, wait->set->addr);
        wait_step = wait->axis->stride_;
        wait_prod_num = wait->set->prod_num;
      }
      op->step = vPipeCubeOp::EncodeStep(set_step, wait_step, wait_prod_num, encoder_.uid_);
    }
    auto code_size = sizeof(vPipeCubeOp);
    auto prog = encoder_.Append(Code::GenEntryC(code_size), code_size);
    encoder_.AssignAic(gen.BlockDim(), prog);
    SwapBind(node);
  }
  void Visit(ParallelNode *node) override {
    auto code = &node->code_;
    encoder_.Reset(code, node->info_);
    Forward(node);
    encoder_.Submit();
    codes_.push_back(code);
  }
  using NodeVisitor::Visit;

  uint64_t GetWsSize() const { return encoder_.ws_size_; }

 private:
  void SwapBind(NDStage *node) {
    auto code = encoder_.CurCode();
    for (auto op : node->swap_ops_) {
      if (op->obj_id_ == kStore) {
        auto offset = encoder_.ws_size_;
        encoder_.ws_size_ += op->Size();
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
  root_.init_ops_.push_back(obj);
}

void SequenceNode::Normalize() {
  auto exchange = [](NDObject *input, NDStage *node) -> NDObject * {
    auto store = SchKernel::GetStore(input);
    if (store != nullptr) {
      auto it = std::find_if(node->swap_ops_.begin(), node->swap_ops_.end(),
                             [store](NDAccess *op) { return op->obj_id_ == kLoad && op->addr_.op == &store->addr_; });
      if (it != node->swap_ops_.end()) {
        return *it;
      }
    } else {
      auto in_node = SchKernel::GetMetaNode(input);
      store = new NDStore(input);
      SchKernel::SetStore(input, store);
      in_node->AppendOp(store);
      in_node->swap_ops_.push_back(store);
    }
    auto load = new NDLoad(&store->addr_, input->shape_ref_, input->type_id_);
    node->AppendOp(load);
    node->swap_ops_.push_back(load);
    return load;
  };
  for (auto op : init_ops_) {
    auto node = SchKernel::GetMetaNode(op);
    if (auto lhs = op->lhs_) {
      if (SchKernel::GetMetaNode(lhs) != node) {
        op->lhs_ = exchange(lhs, node);
      }
      if (auto rhs = op->rhs_) {
        if (SchKernel::GetMetaNode(rhs) != node) {
          op->rhs_ = exchange(rhs, node);
        }
        if (auto flex = static_cast<FlexOp *>(op); (op->flags_ & OBJ_FLAG_XHS) && SchKernel::GetMetaNode(flex->xhs_) != node) {
          flex->xhs_ = exchange(flex->xhs_, node);
        }
      }
    }
    node->AppendOp(op);
  }
  init_ops_.clear();
  NodeNormalizer().Visit(this);
}

uint64_t SchKernel::CodeGen() {
  codes_.clear();
  CodeGenerator codegen(codes_);
  codegen.Visit(&root_);
  return codegen.GetWsSize();
}

void SchKernel::Dump(std::ostringstream &oss, const std::string &indent) { NodeDumper(oss, indent).Visit(&root_); }
}  // namespace dvm
