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
#ifndef _DVM_ACL_UTIL_H_
#define _DVM_ACL_UTIL_H_
#include "acl/acl.h"
#include "aclnnop/aclnn_matmul.h"
#include <iostream>
#include <vector>
#include <algorithm>
#include "dvm.h"
#include "ops.h"

#define ASCEND_CALL(func)                                                                               \
  do {                                                                                                  \
    auto err = (func);                                                                                  \
    if (err != 0) {                                                                                     \
      std::cerr << "Ascend error in function " << #func << " : " << static_cast<int>(err) << std::endl; \
      exit(0);                                                                                          \
    }                                                                                                   \
  } while (0)

namespace dvm {
class TimeProfiler {
 public:
  TimeProfiler();
  ~TimeProfiler();
  void RecordStart();
  void RecordEnd();
  std::tuple<float, float, float> GetResult();

 private:
  float min_us_;
  float max_us_;
  float total_us_;
  aclrtEvent start_, end_;
};

struct AclnnOp {
 public:
  aclTensor *CreateAclTensor(const NDAccess *obj, bool trans = false);
  ~AclnnOp();

 protected:
  std::vector<aclTensor *> inputs_;
  std::vector<aclTensor *> outputs_;
  std::vector<std::vector<int64_t>> shape_;
  uint64_t workspace_size_;
  aclOpExecutor *executor_;
};

struct MatMulOp : public AclnnOp {
 public:
  size_t CodeGen(CubeOp *cube_op);
  void Launch(void *workspace_addr, aclrtStream stream);
};
}  // namespace dvm
#endif  // _DVM_ACL_UTIL_H_