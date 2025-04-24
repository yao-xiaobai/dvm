# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import numpy as np
from dvm.tester import Tester
import pytest
from mpi4py import MPI

def test_reducescatter(comm, rank, size):
    lhs_shape = [512, 256]
    rhs_shape = [256, 1024]
    np.random.seed(1)
    t = Tester(use_pass_opt=True, comm=comm)
    lhs = []
    rhs = []
    mm_res = []
    for i in range(size):
        lhs.append(np.random.normal(0, 0.1, lhs_shape).astype(np.float16).astype(np.float32))
        rhs.append(np.random.normal(0, 0.1, rhs_shape).astype(np.float16).astype(np.float32))
        mm_res.append((lhs[i] @ rhs[i]).astype(np.float16))
    expect_output = np.sum((mm_res[i][lhs_shape[0] // size * rank : lhs_shape[0] // size * (rank + 1), :] for i in range(size)), axis=0)
    t = Tester("mm_rs", comm=comm)
    arg0 = t.load(lhs[rank].astype(np.float16))
    arg1 = t.load(rhs[rank].astype(np.float16))
    mm = t.matmul(arg0, arg1, False, False)
    rs = t.reducescatter(mm)
    t.store_expect(rs, expect_output, 1e-2)
    res = t.run_check()
    assert res
