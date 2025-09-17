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
    n1 = t.new_stage("aiv")
    a = np.random.normal(0, 0.1, [4, 32]).astype(np.float32)
    x0 = t.load(a)
    x1 = t.binary("Add", x0, 0.1)
    x2 = t.store_expect(x1, a + 0.1)

    n2 = t.new_stage("aiv")
    b = np.random.normal(0.5, 0.1, [3, 4, 32]).astype(np.float32)
    y0 = t.load(b)
    y1 = t.unary("Sqrt", y0)

    n3 = t.new_stage("aiv")
    z1 = t.binary("Mul", x1, y1)
    z2 = t.store_expect(z1, (a + 0.1) * np.sqrt(b))

    sch = t.schedule()
    b1 = sch.block_domain()
    sch.add_stage(b1, n1)
    sch.add_stage(b1, n2)
    b2 = sch.block_domain()
    sch.add_stage(b2, n3)
    sch.normalize()

    a1 = sch.tiling_v(n1, 1, 1)
    sch.parallel(a1, b1, 4)
    a2 = sch.tiling_v(n2, 2, 2)
    sch.split(a2, 2)
    sch.parallel(a2, b1, 3)
    a3 = sch.tiling_v(n3, 2, 1)
    sch.parallel(a3, b2, 6)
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
    n1 = t.new_stage("aic")
    a = np.random.normal(0, 0.1, [256, 512]).astype(np.float16)
    x0 = t.matmul(t.load(a), t.load(w), False, False)
    t.store_expect(x0, _matmul_expect(a, w), 2e-3)

    n2 = t.new_stage("aic")
    b = np.random.normal(0, 0.1, [768, 512]).astype(np.float16)
    y0 = t.matmul(t.load(b), t.load(w), False, False)
    t.store_expect(y0, _matmul_expect(b, w), 2e-3)

    sch = t.schedule()
    b1 = sch.block_domain()
    sch.add_stage(b1, n1)
    sch.add_stage(b1, n2)
    sch.normalize()

    a1 = sch.tiling_c(n1, 128, 128, 256, 0, 4)
    sch.parallel(a1, b1, 4)
    a2 = sch.tiling_c(n2, 128, 128, 256, 0, 4)
    sch.parallel(a2, b1, 12)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_cube_vector_parallel():
    t = Tester("sch")
    n1 = t.new_stage("aic")
    a = np.random.normal(0, 0.1, [1024, 512]).astype(np.float16)
    b = np.random.normal(0, 0.1, [512, 1024]).astype(np.float16)
    x0 = t.matmul(t.load(a), t.load(b), False, False)
    t.store_expect(x0, _matmul_expect(a, b), 2e-3)

    n2 = t.new_stage("aiv")
    c = np.random.normal(0, 0.1, [1024, 2048]).astype(np.float32)
    y0 = t.load(c)
    y1 = t.binary("Mul", y0, 0.5)
    t.store_expect(y1, c * 0.5)

    sch = t.schedule()
    b1 = sch.block_domain()
    sch.add_stage(b1, n1)
    sch.add_stage(b1, n2)
    sch.normalize()

    a1 = sch.tiling_c(n1, 128, 128, 256, 0, 4)
    sch.parallel(a1, b1, 16)
    a2 = sch.tiling_v(n2, 1, 1)
    sch.split(a2, 64)
    sch.parallel(a2, b1, 16)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_vector_pipeline():
    t = Tester("sch")
    n1 = t.new_stage("aiv")
    a = np.random.normal(0, 0.1, [8192]).astype(np.float32)
    x0 = t.load(a)
    x1 = t.binary("Add", x0, 0.1)

    n2 = t.new_stage("aiv")
    y1 = t.binary("Mul", x1, 0.5)
    t.store_expect(y1, (a + 0.1) * 0.5)

    sch = t.schedule()
    b1 = sch.block_domain()
    sch.add_stage(b1, n1)
    sch.add_stage(b1, n2)
    sch.normalize()

    a1 = sch.tiling_v(n1, 1, 128)
    a1_1 = sch.split(a1, 16)
    sch.split(a1_1, 4)
    a2 = sch.tiling_v(n2, 1, 128)
    a2_1 = sch.split(a2, 16)
    sch.split(a2_1, 4)
    sch.parallel(a1_1, b1, 4)
    sch.parallel(a2_1, b1, 4)
    sch.pipeline(a1, a2)
    assert (t.run_check())


def test_cv_pipeline():
    t = Tester("sch")
    n1 = t.new_stage("aic")
    a = np.random.normal(0, 0.1, [2048, 512]).astype(np.float16)
    b = np.random.normal(0, 0.1, [512, 2048]).astype(np.float16)
    x0 = t.matmul(t.load(a), t.load(b), False, False)

    n2 = t.new_stage("aiv")
    y1 = t.binary("Mul", x0, 0.5)
    t.store_expect(y1, _matmul_expect(a, b) * 0.5)

    sch = t.schedule()
    b1 = sch.block_domain()
    sch.add_stage(b1, n1)
    sch.add_stage(b1, n2)
    sch.normalize()

    a1 = sch.tiling_c(n1, 128, 256, 128, 0, 4)
    a1_1 = sch.view(a1, 64)
    a2 = sch.tiling_v(n2, 1, 1)
    a2_1 = sch.view(a2, 512)
    sch.split(a2, 128)
    sch.parallel(a1, b1, 8)
    sch.parallel(a2, b1, 4)
    sch.pipeline(a1_1, a2_1)
    assert(t.run_check())


def test_vc_pipeline():
    t = Tester("sch")
    n1 = t.new_stage("aiv")
    a = np.random.normal(0, 0.1, [2048, 512]).astype(np.float16)
    x0 = t.binary("Mul", t.load(a), 0.5)

    n2 = t.new_stage("aic")
    b = np.random.normal(0, 0.1, [512, 2048]).astype(np.float16)
    y0 = t.matmul(x0, t.load(b), False, False)
    t.store_expect(y0, _matmul_expect(a * 0.5, b))

    sch = t.schedule()
    b1 = sch.block_domain()
    sch.add_stage(b1, n1)
    sch.add_stage(b1, n2)
    sch.normalize()

    a1 = sch.tiling_v(n1, 1, 1)
    a1_1 = sch.view(a1, 512)
    a2 = sch.tiling_c(n2, 128, 256, 128, 0, 4)
    a2_1 = sch.view(a2, 64)
    sch.split(a1, 128)
    sch.parallel(a1, b1, 4)
    sch.parallel(a2, b1, 8)
    sch.pipeline(a1_1, a2_1)
    assert(t.run_check())
