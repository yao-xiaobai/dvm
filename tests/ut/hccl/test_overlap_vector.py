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

def _expect_ar(a):
    t = Tester("hccl")
    x1 = t.load(a)
    x2 = t.allreduce("sum", x1)
    x3 = t.store(x2)
    t.run()
    return t.output(x3) 

def test_vec_ar(comm):
    t = Tester("comm_pipe")
    t.stage_switch("static")
    np.random.seed(2)
    a = np.random.normal(0, 1, [4, 8192]).astype(np.float32)
    x1 = t.load(a)
    x2 = t.binary("Add", x1, 0.1)
    x3 = t.binary("Mul", x2, 0.5)
    x4 = t.stage_store(x3)
    t.stage_switch("hccl")
    x5 = t.stage_load(x4)
    x6 = t.allreduce("sum", x5)
    t.store_expect(x6, (a + 0.1) * 0.5 * t.rank_size())
    assert (t.run_check())

def test_ar_vec(comm):
    t = Tester("comm_pipe")
    np.random.seed(1)
    a = np.random.normal(0, 1, [4, 8192]).astype(np.float32)
    t.stage_switch("hccl")
    x1 = t.load(a)
    x2 = t.allreduce(x1)
    x3 = t.stage_store(x2)
    t.stage_switch("static")
    x4 = t.stage_load(x3)
    x5 = t.binary("Add", x4, 0.1)
    x6 = t.binary("Mul", x5, 0.5)
    t.store_expect(x6, (a * t.rank_size() + 0.1) * 0.5)
    assert (t.run_check())

def test_ag_vec(comm):
    t = Tester("comm_pipe")
    np.random.seed(1)
    a = np.random.normal(0, 1, [8192]).astype(np.float32)
    t.stage_switch("hccl")
    x1 = t.load(a)
    x2 = t.allgather(x1)
    x3 = t.stage_store(x2)
    t.stage_switch("static")
    x4 = t.stage_load(x3)
    x5 = t.binary("Add", x4, 0.1)
    x6 = t.binary("Mul", x5, 0.5)
    rank_size = t.rank_size()
    expect_x3 = np.reshape(np.repeat(np.reshape(a, [1, 8192]), rank_size, 0), [rank_size * 8192])
    t.store_expect(x6, (expect_x3 + 0.1) * 0.5)
    assert(t.run_check())

def test_vec_rs(comm):
    t = Tester("comm_pipe")
    rank_size = t.rank_size()
    np.random.seed(1)
    ax = np.random.normal(0, 1, [8192]).astype(np.float32)
    a = np.reshape(np.repeat(np.reshape(ax, [1, 8192]), rank_size, 0), [rank_size * 8192])
    t.stage_switch("static")
    x1 = t.load(a)
    x2 = t.binary("Add", x1, 0.1)
    x3 = t.binary("Mul", x2, 0.5)
    x4 = t.stage_store(x3)
    t.stage_switch("hccl")
    x5 = t.stage_load(x4)
    x6 = t.reducescatter(x5)
    t.store_expect(x6, (ax + 0.1) * 0.5 * float(rank_size))
    assert(t.run_check())

