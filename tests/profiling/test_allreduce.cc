/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "profiling.h"
using namespace dvm;

int main() {
  ASCEND_CALL(rtSetDevice(0));
  Tensor<float> a({16384,30}, 56412.0f);
  Tensor<float> b({16384,30}, 9.0f);
  Tensor<float> c({16384,30}, 9.0f);
  Tensor<float> d({16384,30}, 9.0f);
  Tensor<float> o1({16384,30});
  Tensor<float> o2({16384,30});
  Kernel kernel;
  kernel.Reset(kStaticShape);
  auto in1 = kernel.Load(a.dev_, a.shape_ref_.get(), DType::kFloat32);
  // auto in3 = kernel.Load(c.dev_, c.shape_ref_.get(), DType::kFloat32);

  auto a2 = kernel.Unary(UnaryOpType::kSqrt, in1);
  (void)kernel.Store(o1.dev_, a2);
  auto in2 = kernel.Load(b.dev_, b.shape_ref_.get(), DType::kFloat32);
  auto a3 = kernel.Binary(BinaryOpType::kAdd, a2, in2);
  in2 = kernel.Load(c.dev_, b.shape_ref_.get(), DType::kFloat32);
  a3 = kernel.Binary(BinaryOpType::kAdd, a3, in2);
  in2 = kernel.Load(d.dev_, b.shape_ref_.get(), DType::kFloat32);
  a3 = kernel.Binary(BinaryOpType::kAdd, a3, in2);

  auto a4 = kernel.Unary(UnaryOpType::kSqrt, a3);
  // auto d_dvm = kernel.Binary(BinaryOpType::kDiv, b_dvm, c_dvm);
  // auto g_dvm = kernel.Binary(BinaryOpType::kMul, f_dvm, a_dvm);

  // kernel.GetImpl()->SetTile(0,0,200);
  (void)kernel.Store(o2.dev_, a4);
  auto workspace = PrepareWorkspace(kernel.CodeGen());
  kernel.Launch(workspace, nullptr);

  ASCEND_CALL(rtStreamSynchronize(nullptr));
  std::cout << kernel.Das() << '\n';
  if (workspace) {
    ASCEND_CALL(rtFree(workspace));
  }
  ASCEND_CALL(rtDeviceReset(0));
}
