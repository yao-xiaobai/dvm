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

comm = MPI.COMM_WORLD
rank_id = comm.Get_rank()
rank_size = comm.Get_size()

m = 4096
n = 4096
k = 32768
shape_lhs = [m, k]
shape_rhs = [k, n]
lhs = np.random.normal(0, 0.1, shape_lhs).astype(np.float16)
rhs = np.random.normal(0, 0.1, shape_rhs).astype(np.float16)
temp = np.random.normal(0, 0.1, [shape_lhs[0], shape_rhs[1]]).astype(np.float16)

t = Tester("mix")
arg0 = t.load(lhs)
arg1 = t.load(rhs)
mm = t.matmul(arg0, arg1, False, False)
out = t.store(mm)
print(t.run_perf())

t = Tester(comm=comm)
arg0 = t.load(temp)
rs = t.reducescatter(arg0)
out = t.store(rs)
print(t.run_perf())

t = Tester("mm_rs", comm=comm)
arg0 = t.load(lhs)
arg1 = t.load(rhs)
mm = t.matmul(arg0, arg1, False, False)
rs = t.reducescatter(mm)
out = t.store(rs)
print(t.run_perf())
