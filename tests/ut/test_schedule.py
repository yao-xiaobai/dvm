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

import pytest
import numpy as np
from dvm.tester import Tester
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_vector_parallel():
    t = Tester("sch")
    n1 = t.add_stage("aiv")
    a = np.random.normal(0, 0.1, [4, 32]).astype(np.float32)
    x0 = t.load(a)
    x1 = t.binary("Add", x0, 0.1)
    x2 = t.store_expect(x1, a + 0.1)

    n2 = t.add_stage("aiv")
    b = np.random.normal(0.5, 0.1, [4, 32]).astype(np.float32)
    y0 = t.load(b)
    y1 = t.unary("Sqrt", y0)

    n3 = t.add_stage("aiv")
    z1 = t.binary("Mul", x1, y1)
    z2 = t.store_expect(z1, (a + 0.1) * np.sqrt(b))

    t.set_max_thread(n1, 10)
    t.set_max_thread(n2, 10)
    t.parallel(n1, n2)
    t.schedule()
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def _matmul_expect(a, b, trans_a=False, trans_b=False):
    out_type = a.dtype
    if trans_a:
        a = a.T
    if trans_b:
        b = b.T
    return np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(out_type)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_cube_parallel():
    t = Tester("sch")
    w = np.random.normal(0, 0.1, [512, 1024]).astype(np.float16)
    n1 = t.add_stage("aic")
    a = np.random.normal(0, 0.1, [256, 512]).astype(np.float16)
    x0 = t.matmul(t.load(a), t.load(w), False, False)
    t.store_expect(x0, _matmul_expect(a, w), 2e-3)

    n2 = t.add_stage("aic")
    b = np.random.normal(0, 0.1, [768, 512]).astype(np.float16)
    y0 = t.matmul(t.load(b), t.load(w), False, False)
    t.store_expect(y0, _matmul_expect(b, w), 2e-3)

    t.set_max_thread(n1, 10)
    t.set_max_thread(n2, 10)
    t.parallel(n1, n2)
    t.schedule()
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_cube_vector_parallel():
    t = Tester("sch")
    n1 = t.add_stage("aic")
    a = np.random.normal(0, 0.1, [1024, 512]).astype(np.float16)
    b = np.random.normal(0, 0.1, [512, 1024]).astype(np.float16)
    x0 = t.matmul(t.load(a), t.load(b), False, False)
    t.store_expect(x0, _matmul_expect(a, b), 2e-3)

    n2 = t.add_stage("aiv")
    c = np.random.normal(0, 0.1, [1024, 2048]).astype(np.float32)
    y0 = t.load(c)
    y1 = t.binary("Mul", y0, 0.5)
    t.store_expect(y1, c * 0.5)

    t.parallel(n1, n2)
    t.schedule()
    assert (t.run_check())
