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

#include "ckernel.h"
#include "comm.h"

namespace dvm {
namespace {
const HcclDataType dtype_to_hccl[DType::kTypeEnd] = {HCCL_DATA_TYPE_INT8, HCCL_DATA_TYPE_FP16,  HCCL_DATA_TYPE_BFP16,
                                                     HCCL_DATA_TYPE_FP32, HCCL_DATA_TYPE_INT32, HCCL_DATA_TYPE_INT64};
}  // namespace

void ShardKernel::ShardDas(std::ostringstream &oss) {
  if (body_.code) {
    oss << "// [body] stride=" << body_.stride << ", repeat=" << body_.repeat << std::endl;
    body_.code->DisAssemble(oss);
  }
  if (tail_.code) {
    oss << "// [tail] stride=" << body_.stride << ", repeat=" << body_.repeat << std::endl;
    tail_.code->DisAssemble(oss);
  }
}

void ShardVector::ShardAppend(NDObject *obj) { build_ops_.push_back(obj); }

uint64_t ShardVector::ShardGen(int npart) {
  Normalize();
  if (ktype_ == kStaticShape) {
    auto bb = pass::BasicBlock(objects_, build_ops_);
    for (auto pass : pass::passes) {
      pass(bb);
    }
    bb.Export(objects_);
  }
  BuildDomain(objects_);
  NormalizeDomain();
  // build kernels
  auto &dims = root_dom_.DomObject()->nd_.data->dims;
  ShardParam shard;
  shard.base = dims.size() - 1;
  shard.sink = false;
  shard.dom = &dims;
  shard.tail[0] = 0;
  shard.stride[0] = 0;
  uint64_t tile_space = dims.back();  // TODO: mutli dims
  auto body_tile = tile_space / npart;
  auto tail_tile = tile_space % npart;
  int64_t stride = 1;
  for (size_t i = 0; i < dims.size() - 1; ++i) {
    stride *= dims[i];
  }
  uint64_t core_total = System::Instance().CoreNum();
  if (tail_tile > 0) {
    shard.tile[0] = tail_tile;
    root_dom_.Shard(shard);
    root_dom_.ClearShard();
    tail_.ws = DoCodeGen(core_total);
    tail_.code = &tail_code_;
    tail_.repeat = 1;
    tail_.stride = stride * tail_tile;
    RecordBinds<false>(tail_.binds);
    tail_code_ = std::move(code_);
  }
  shard.tile[0] = body_tile;
  root_dom_.Shard(shard);
  root_dom_.ClearShard();
  body_.ws = DoCodeGen(core_total);
  body_.code = &code_;
  body_.repeat = tail_tile > 0 ? npart - 1 : npart;
  body_.stride = stride * body_tile;
  RecordBinds<true>(body_.binds);
  return body_.ws * npart;
}

void ShardVector::ShardDump(std::ostringstream &oss, const std::string &indent) { VectorKernel::Dump(oss, indent); }

void ShardVector::Optimize() {}

void ShardVector::Append(NDObject *obj) {}

CommTask::CommTask(NDObject *ops[]) {
  input_ = static_cast<NDAccess *>(ops[0]);
  comm_ = static_cast<CommOp *>(ops[1]);
  output_ = static_cast<NDAccess *>(ops[2]);
  input_->addr_.reloc_ = &input_->addr_.data;
  output_->addr_.reloc_ = &output_->addr_.data;
  auto hccl = static_cast<const HcclComm *>(comm_->comm_);
  domain_ = hccl ? hccl->Hccl() : nullptr;
  data_type_ = dtype_to_hccl[comm_->type_id_];
}

CommTaskHandler::~CommTaskHandler() {
  if (comm_) delete comm_;
  for (int i = 0; i < append_idx_; ++i) {
    delete build_ops_[i];
  }
}

void CommTaskHandler::BuildComm() {
  auto comm_id = build_ops_[1]->obj_id_;
  if (comm_id == kAllReduce) {
    comm_ = new AllReduceCommTask(build_ops_);
  }
}

int AllReduceCommTask::Launch(uint64_t offset, uint64_t count, void *stream) {
  offset *= ITEM_SIZE[comm_->type_id_];
  auto send_buf = reinterpret_cast<uint8_t *>(input_->addr_.gm) + offset;
  auto recv_buf = reinterpret_cast<uint8_t *>(output_->addr_.gm) + offset;
  ERROR_CHECK(HcclAllReduce(send_buf, recv_buf, count, data_type_, op_, domain_, stream));
  return 0;
}

void AllReduceCommTask::Dump(std::ostringstream &oss, const std::string &indent) {
  oss << indent << "AllReduce " << output_->addr_.gm << ", " << input_->addr_.gm;
}

int HcclCommWrap::LaunchWrap(void *workspace, void *stream) {
  if (stream) {
    return comm_->Launch(0, count_, stream);
  }
  auto comm_stream = System::Instance().CommStream();
  aclrtEvent event;
  ERROR_CHECK(aclrtCreateEvent(&event));
  auto ret = comm_->Launch(0, count_, comm_stream);
  ERROR_CHECK(aclrtRecordEvent(event, comm_stream));
  ERROR_CHECK(aclrtStreamWaitEvent(stream, event));
  ERROR_CHECK(aclrtResetEvent(event, stream));
  ERROR_CHECK(aclrtDestroyEvent(event));
  return ret;
}

bool HcclCommWrap::DasWrap(std::ostringstream &oss) {
  comm_->Dump(oss, "");
  return false;
}

HcclCommKernel::~HcclCommKernel() {
  if (wrap_) {
    delete wrap_;
  }
}

void HcclCommKernel::Append(NDObject *obj) { comm_.Append(obj); }

uint64_t HcclCommKernel::CodeGen() {
  auto task = comm_.Task();
  if (wrap_ == nullptr) {
    wrap_ = new HcclCommWrap(task);
    code_.InsertWrap(wrap_);
  }
  task->Normalize();
  auto input = task->input_;
  wrap_->count_ = input->Size() / ITEM_SIZE[input->type_id_];
  return 0;
}

void HcclCommKernel::Dump(std::ostringstream &oss, const std::string &indent) {
  oss << indent << "hccl() {" << std::endl;
  if (auto task = comm_.Task()) {
    task->Dump(oss, indent + "  ");
  }
  oss << std::endl << indent << "}";
}

int PrevCommWrap::LaunchWrap(void *workspace, void *stream) {
  uint64_t offset = 0;
  auto ws_ptr = static_cast<uint8_t *>(workspace);
  ws_ptr += stage_reloc_.Reloc(workspace);
  auto comm_stream = System::Instance().CommStream();
  auto pipe_launch = [&offset, &ws_ptr, comm_stream, stream, this](ShardKernel::ShardCode &code) {
    for (uint64_t j = 0; j < code.repeat; ++j) {
      code.Reloc(offset);
      code.code->Launch(ws_ptr, stream);
      ERROR_CHECK(aclrtRecordEvent(event_, stream));
      ERROR_CHECK(aclrtStreamWaitEvent(comm_stream, event_));
      comm_->Launch(offset, code.stride, comm_stream);
      ws_ptr += code.ws;
      offset += code.stride;
    }
  };
  pipe_launch(kernel_->body_);
  if (kernel_->tail_.code) {
    pipe_launch(kernel_->tail_);
  }
  // TODO: donot wait if comm_stream is from user
  ERROR_CHECK(aclrtRecordEvent(event_, comm_stream));
  ERROR_CHECK(aclrtStreamWaitEvent(stream, event_));
  ERROR_CHECK(aclrtResetEvent(event_, stream));
  return 0;
}

int CommPostWrap::LaunchWrap(void *workspace, void *stream) {
  uint64_t offset = 0;
  auto ws_ptr = static_cast<uint8_t *>(workspace);
  ws_ptr += stage_reloc_.Reloc(workspace);
  auto comm_stream = System::Instance().CommStream();
  auto pipe_launch = [&offset, &ws_ptr, comm_stream, stream, this](ShardKernel::ShardCode &code) {
    for (uint64_t j = 0; j < code.repeat; ++j) {
      comm_->Launch(offset, code.stride, comm_stream);
      ERROR_CHECK(aclrtRecordEvent(event_, comm_stream));
      ERROR_CHECK(aclrtStreamWaitEvent(stream, event_));
      code.Reloc(offset);
      code.code->Launch(ws_ptr, stream);
      ws_ptr += code.ws;
      offset += code.stride;
    }
  };
  pipe_launch(kernel_->body_);
  if (kernel_->tail_.code) {
    pipe_launch(kernel_->tail_);
  }
  ERROR_CHECK(aclrtResetEvent(event_, stream));
  return 0;
}

CommPipeKernel::~CommPipeKernel() {
  if (wrap_) {
    delete wrap_;
  }
  if (prev_) {
    delete prev_;
  }
  if (post_) {
    delete post_;
  }
}

void CommPipeKernel::StageSwitch(KernelType type) {
  if (type == kHccl) {
    curr_ = nullptr;
    return;
  }
  if (type == kStaticShape || type == kDynShape) {
    curr_ = new ShardVector(type);
  } else {
    ASSERT(0);
  }
  if (comm_.Task()) {
    post_ = curr_;
  } else {
    prev_ = curr_;
  }
}

void CommPipeKernel::Append(NDObject *obj) {
  if (curr_) {
    curr_->AppendOp(obj);
  } else {
    comm_.Append(obj);
  }
}

uint64_t CommPipeKernel::CodeGen() {
  if (mode_ == kModeNone) {
    if (prev_ == nullptr) {
      ASSERT(post_ != nullptr);
      auto task = comm_.Task();
      wrap_ = new CommPostWrap(task, post_);
      task->output_offset_ = true;
      mode_ = kCommPost;
    } else if (post_ == nullptr) {
      wrap_ = new PrevCommWrap(prev_, comm_.Task());
      mode_ = kPrevComm;
    } else {
      mode_ = kPrevCommPost;
      // TODO: wrap_
    }
    code_.InsertWrap(wrap_);
  }
  // TODO: based on CommTask's input/output shape, foldprop of prev/post kernel to get outer elemwise dims to shard
  int npart = 2;
  if (mode_ == kPrevComm) {
    uint64_t ws = prev_->ShardGen(npart);
    auto wrap = static_cast<PrevCommWrap *>(wrap_);
    auto task = comm_.Task();
    task->Normalize();
    if (task->input_->CheckFlag(OBJ_FLAG_STAGE_IO)) {
      auto size = task->input_->Size();
      auto &reloc = wrap->stage_reloc_;
      reloc.from = &(GetStageStore(task->input_)->addr_);
      reloc.to = &task->input_->addr_;
      reloc.stride = size;
      ws += size;
    }
    return ws;
  } else if (mode_ == kCommPost) {
    uint64_t ws = post_->ShardGen(npart);
    auto wrap = static_cast<CommPostWrap *>(wrap_);
    auto task = comm_.Task();
    task->Normalize();
    if (task->output_->CheckFlag(OBJ_FLAG_STAGE_IO)) {
      auto size = task->output_->Size();
      auto &reloc = wrap->stage_reloc_;
      reloc.from = &task->output_->addr_;
      for (auto io : post_->ios_) {
        if (io->CheckFlag(OBJ_FLAG_STAGE_IO)) {
          ASSERT(GetStageStore(io) == task->output_);
          reloc.to = &io->addr_;
          break;
        }
      }
      reloc.stride = size;
      ws += size;
    }
    return ws;
  }
  return 0;
}

void CommPipeKernel::Dump(std::ostringstream &oss, const std::string &indent) {
  oss << indent << "CommPipe() {" << std::endl;
  auto child_indent = indent + "  ";
  if (prev_) {
    oss << child_indent << "// prev kernel" << std::endl;
    prev_->ShardDump(oss, child_indent);
    oss << std::endl;
  }
  oss << child_indent << "// comm" << std::endl;
  if (auto task = comm_.Task()) {
    task->Dump(oss, child_indent);
    oss << std::endl;
  }
  if (post_) {
    oss << child_indent << "// post kernel" << std::endl;
    post_->ShardDump(oss, child_indent);
    oss << std::endl;
  }
  oss << indent << "}";
}

std::string &CommPipeKernel::DisAssemble() {
  std::ostringstream oss;
  if (prev_) {
    oss << "// prev kernel" << std::endl;
    prev_->ShardDas(oss);
    oss << std::endl;
  }
  oss << "// comm" << std::endl;
  if (auto task = comm_.Task()) {
    task->Dump(oss, "");
    oss << std::endl;
  }
  if (post_) {
    oss << "// post kernel" << std::endl;
    post_->ShardDas(oss);
    oss << std::endl;
  }
  dump_str_ = oss.str();
  return dump_str_;
}
}  // namespace dvm
