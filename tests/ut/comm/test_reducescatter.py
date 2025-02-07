# Copyright 2024 Huawei Technologies Co., Ltd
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


def reducescatter(arrs, rank_id=None):
    rank_size = len(arrs)
    split_arrs = [np.array_split(arrs[i], rank_size) for i in range(rank_size)]
    if rank_id is not None:
        return np.sum([split_arrs[j][rank_id] for j in range(rank_size)], axis=0)
    return [
        np.sum([split_arrs[j][i] for j in range(rank_size)], axis=0)
        for i in range(rank_size)
    ]


@pytest.mark.parametrize(
    "shape", [[4, 256], [4, 16384], [4, 32, 256], [4, 1278487], [32, 256]]
)
def test_reducescatter(comm, rank, size, shape):
    np.random.seed(1)
    if shape[0] < size:
        shape[0] = size
    t = Tester(use_pass_opt=True, comm=comm)
    inputs = []
    for i in range(size):
        inputs.append(np.random.normal(0.1, 1, shape).astype(np.float32))
    expect = reducescatter(inputs, rank)

    x1 = t.load(inputs[rank])
    x2 = t.reducescatter(x1)
    x3 = t.unary("Abs", x2)
    t.store_expect(x3, np.abs(expect), 0.01)
    res = t.run_check()
    assert res

@pytest.mark.parametrize("m", [1024])
@pytest.mark.parametrize("k", [1024])
@pytest.mark.parametrize("n", [1024])
def test_matmul_reducescatter(comm, rank, size, m, n, k):
    np.random.seed(1)

    t = Tester("mix", use_pass_opt=True, comm=comm)
    shape_a = [m, k]
    shape_b = [k, n]

    inputs_a = []
    inputs_b = []
    mats = []
    for i in range(size):
        inputs_a.append(np.random.normal(0, 0.01, shape_a).astype(np.float16))
        inputs_b.append(np.random.normal(0, 0.01, shape_b).astype(np.float16))
        mats.append(
            np.matmul(
                inputs_a[i].astype(np.float32), inputs_b[i].astype(np.float32)
            ).astype(np.float16)
        )
    expect = reducescatter(mats, rank)

    x1 = t.load(inputs_a[rank])
    x2 = t.load(inputs_b[rank])
    c = t.matmul(x1, x2, False, False)
    x3 = t.reducescatter(c)
    t.store_expect(x3, expect, 0.01)
    res = t.run_check()
    assert res