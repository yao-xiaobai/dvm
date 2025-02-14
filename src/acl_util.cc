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

#include "acl_util.h"
#include <iostream>
#include <vector>
#include <algorithm>

namespace dvm {
aclDataType GetAclType(DType type) {
  if (type == DType::kFloat32) {
    return aclDataType::ACL_FLOAT;
  } else if (type == DType::kFloat16) {
    return aclDataType::ACL_FLOAT16;
  } else if (type == DType::kBFloat16) {
    return aclDataType::ACL_BF16;
  } else if (type == DType::kInt32) {
    return aclDataType::ACL_INT32;
  } else if (type == DType::kBool) {
    return aclDataType::ACL_BOOL;
  }
  return aclDataType::ACL_DT_UNDEFINED;
}

TimeProfiler::TimeProfiler() : min_us_(1e6), max_us_(0.0f), total_us_(0.0f) {
  ASCEND_CALL(aclrtCreateEvent(&start_));
  ASCEND_CALL(aclrtCreateEvent(&end_));
}

TimeProfiler::~TimeProfiler() {
  ASCEND_CALL(aclrtDestroyEvent(start_));
  ASCEND_CALL(aclrtDestroyEvent(end_));
}

void TimeProfiler::RecordStart() { ASCEND_CALL(aclrtRecordEvent(start_, nullptr)); }

void TimeProfiler::RecordEnd() {
  ASCEND_CALL(aclrtRecordEvent(end_, nullptr));
  ASCEND_CALL(aclrtSynchronizeStream(nullptr));
  float time_us = 0.0f;
  ASCEND_CALL(aclrtEventElapsedTime(&time_us, start_, end_));
  time_us *= 1000.0;
  min_us_ = std::min(min_us_, time_us);
  max_us_ = std::max(max_us_, time_us);
  total_us_ += time_us;
}

std::tuple<float, float, float> TimeProfiler::GetResult() { return std::make_tuple(min_us_, max_us_, total_us_); }

aclTensor *AclnnOp::CreateAclTensor(const NDAccess *obj, bool trans) {
  auto &shape = shape_.emplace_back(obj->shape_ref_->data, obj->shape_ref_->data + obj->shape_ref_->size);
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  if (trans) {
    std::swap(shape[shape.size() - 1], shape[shape.size() - 2]);
    std::swap(strides[strides.size() - 1], strides[strides.size() - 2]);
  }
  return aclCreateTensor(shape.data(), shape.size(), GetAclType(obj->type_id_), strides.data(), 0,
                         aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
                         reinterpret_cast<void *>(*(obj->addr_.reloc_)));
}

AclnnOp::~AclnnOp() {
  for (auto op : inputs_) {
    aclDestroyTensor(op);
  }
  for (auto op : outputs_) {
    aclDestroyTensor(op);
  }
}

size_t MatMulOp::CodeGen(CubeOp *cube_op) {
  int8_t cubeMathType = 1;
  workspace_size_ = 0;
  inputs_.emplace_back(CreateAclTensor(static_cast<NDAccess *>(cube_op->lhs_), cube_op->trans_a_));
  inputs_.emplace_back(CreateAclTensor(static_cast<NDAccess *>(cube_op->rhs_), cube_op->trans_b_));
  outputs_.emplace_back(CreateAclTensor(static_cast<NDAccess *>(cube_op->output_)));
  ASCEND_CALL(
    aclnnMatmulGetWorkspaceSize(inputs_[0], inputs_[1], outputs_[0], cubeMathType, &workspace_size_, &executor_));
  ASCEND_CALL(aclSetAclOpExecutorRepeatable(executor_));
  return workspace_size_;
}
void MatMulOp::Launch(void *workspace_addr, aclrtStream stream) {
  ASCEND_CALL(aclnnMatmul(workspace_addr, workspace_size_, executor_, stream));
}
}  // namespace dvm