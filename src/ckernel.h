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

#ifndef _DVM_C_KERNEL_H_
#define _DVM_C_KERNEL_H_

#include "hccl/hccl.h"
#include "kernel.h"

namespace dvm {
class ShardKernel {
 public:
  virtual ~ShardKernel() {}
  void AppendOp(NDObject *op) {
    if (op->IsLoad() || op->IsStore()) {
      ios_.push_back(static_cast<NDAccess *>(op));
    }
    ShardAppend(op);
  }
  virtual void ShardAppend(NDObject *op) = 0;
  virtual uint64_t ShardGen(int npart) = 0;
  virtual uint64_t ShardGen(int rank_size, int npart) = 0;
  virtual void ShardDump(std::ostringstream &oss, const std::string &indent) = 0;
  void ShardDas(std::ostringstream &oss);

  struct ShardBind {
    ShardBind() = default;
    ShardBind(const NDAccess *io) {
      reloc = &io->addr_;
      addr = reloc->reloc_;
      factor = ITEM_SIZE[io->type_id_];
      bias = 0;
    }
    ShardBind(ShardBind *base, uint64_t *addr_, uint64_t factor_, uint64_t bias_) {
      reloc = base->reloc;
      addr = addr_;
      factor = factor_;
      bias = bias_;
    }
    void Reloc(uint64_t offset) { *addr = reloc->data + (offset * factor + bias); }
    const RelocAddr *reloc;
    uint64_t *addr;
    uint64_t factor;
    uint64_t bias;
  };

  struct ShardCode {
    void Reloc(uint64_t offset) {
      for (auto &b : binds) {
        b.Reloc(offset);
      }
    }
    Code *code{nullptr};
    uint64_t stride;
    uint64_t ws;
    uint64_t repeat;
    std::vector<ShardBind> binds;  // TODO: 1) broadcast;  2) inner bind
  };

  ShardCode body_;
  ShardCode tail_;
  std::vector<NDAccess *> ios_;
};

class ShardVector : public ShardKernel, public VKernelS {
 public:
  ShardVector(KernelType type) : ShardKernel(), VKernelS(type) {}
  void ShardAppend(NDObject *obj) override;
  uint64_t ShardGen(int npart) override;
  uint64_t ShardGen(int rank_size, int npart) override;
  void ShardDump(std::ostringstream &oss, const std::string &indent) override;

 protected:
  template <bool redirect>
  void RecordBinds(std::vector<ShardBind> &binds) {
    binds.clear();
    binds.reserve(ios_.size());
    for (auto io : ios_) {
      binds.emplace_back(io);
      if (redirect) {
        io->addr_.Update(&io->addr_.data);
      }
    }
  }

  uint64_t GenRankParallel(uint64_t rank_size, uint64_t rank_stride, uint64_t part_stride, std::vector<ShardBind> &binds);

  Code tail_code_;
};

class CommTask {
 public:
  CommTask(NDObject *ops[]);
  virtual ~CommTask() {}
  virtual void Normalize() {}  // update shape etc.
  virtual int Launch(uint64_t offset, uint64_t count, void *stream) = 0;
  virtual void Dump(std::ostringstream &oss, const std::string &indent) = 0;

  NDAccess *input_;
  NDAccess *output_;
  CommOp *comm_;
  HcclDataType data_type_;
  HcclComm domain_;
  bool output_offset_{false};
};

class CommTaskHandler {
 public:
  CommTaskHandler() = default;
  ~CommTaskHandler();

  void Append(NDObject *op) {
    ASSERT(append_idx_ < 3);
    build_ops_[append_idx_++] = op;
    if (append_idx_ == 3) {
      BuildComm();
    }
  }

  CommTask *Task() const { return comm_; }

 private:
  void BuildComm();
  CommTask *comm_{nullptr};
  NDObject *build_ops_[3];
  int append_idx_{0};
};

class AllReduceTask : public CommTask {
 public:
  AllReduceTask(NDObject *ops[]) : CommTask(ops) {
    op_ = HCCL_REDUCE_SUM;
    output_->shape_ref_ = input_->shape_ref_;
  }
  int Launch(uint64_t offset, uint64_t count, void *stream) override;
  void Dump(std::ostringstream &oss, const std::string &indent) override;

 protected:
  HcclReduceOp op_;
};

class AllGatherTask : public CommTask {
 public:
  AllGatherTask(NDObject *ops[]) : CommTask(ops) {}
  void Normalize() override;
  int Launch(uint64_t offset, uint64_t count, void *stream) override;
  void Dump(std::ostringstream &oss, const std::string &indent) override;
};

class ReduceScatterTask : public CommTask {
 public:
  ReduceScatterTask(NDObject *ops[]) : CommTask(ops) {
    op_ = HCCL_REDUCE_SUM;
  }
  void Normalize() override;
  int Launch(uint64_t offset, uint64_t count, void *stream) override;
  void Dump(std::ostringstream &oss, const std::string &indent) override;
 protected:
  HcclReduceOp op_;
};

class HcclCommWrap : public CodeWrap {
 public:
  HcclCommWrap(CommTask *comm) : comm_(comm) {}
  int LaunchWrap(void *workspace, void *stream) override;
  void DasWrap(std::ostringstream &oss) override;

 private:
  CommTask *comm_;
  uint64_t count_;
  friend class HcclCommKernel;
};

class HcclCommKernel : public VKernel {
 public:
  HcclCommKernel() : VKernel(KernelType::kKernelTypelEnd) {}
  ~HcclCommKernel() override;

  void Append(NDObject *obj) override;
  uint64_t CodeGen() override;
  void Dump(std::ostringstream &oss, const std::string &indent) override;

 private:
  HcclCommWrap *wrap_{nullptr};
  CommTaskHandler comm_;
};

class PrevCommWrap : public CodeWrap {
 public:
  PrevCommWrap(ShardKernel *prev, CommTask *comm) : kernel_(prev), comm_(comm) { aclrtCreateEventExWithFlag(&event_, ACL_EVENT_SYNC); }
  ~PrevCommWrap() { aclrtDestroyEvent(event_); }
  int LaunchWrap(void *workspace, void *stream) override;

  struct StageReloc {
    uint64_t Reloc(void *gm) {
      if (from == nullptr) return 0;
      from->Reloc(gm);
      to->Reloc(gm);
      return stride;
    }
    RelocAddr *from{nullptr};
    RelocAddr *to;
    uint64_t stride;
  };
  StageReloc stage_reloc_;

 protected:
  ShardKernel *kernel_;
  CommTask *comm_;
  aclrtEvent event_;
};

class CommPostWrap : public PrevCommWrap {
 public:
  CommPostWrap(CommTask *comm, ShardKernel *post) : PrevCommWrap(post, comm) {}
  int LaunchWrap(void *workspace, void *stream) override;
};

class CommPipeKernel : public VKernel {
 public:
  CommPipeKernel() : VKernel(KernelType::kKernelTypelEnd) {}
  ~CommPipeKernel() override;

  void StageStore(NDAccess *store) {
    store->SetFlag(OBJ_FLAG_STAGE_IO);
    Append(store);
  }

  void StageLoad(NDAccess *load, NDAccess *store) {
    load->SetFlag(OBJ_FLAG_STAGE_IO);
    SetStageStore(load, store);
    load->shape_ref_ = store->shape_ref_;
    Append(load);
  }

  void SwitchComm() { curr_ = nullptr; }
  void StageSwitch(KernelType type);
  void Append(NDObject *obj) override;
  uint64_t CodeGen() override;
  void Dump(std::ostringstream &oss, const std::string &indent) override;
  std::string &DisAssemble() override;

 protected:
  static void SetStageStore(NDAccess *op, NDAccess *store) { op->addr_.gm = static_cast<void *>(store); }
  static NDAccess *GetStageStore(NDAccess *op) { return static_cast<NDAccess *>(op->addr_.gm); }

  enum Mode { kModeNone, kPrevComm, kCommPost, kPrevCommPost };

  Mode mode_{kModeNone};
  ShardKernel *prev_{nullptr};
  ShardKernel *post_{nullptr};
  ShardKernel *curr_{nullptr};
  CodeWrap *wrap_{nullptr};
  CommTaskHandler comm_;
};
}  // namespace dvm
#endif  // _DVM_C_KERNEL_H_
