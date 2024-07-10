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

import pytest
import numpy as np
from dvm.tester import Tester

@pytest.mark.parametrize('shape1 ,shape2', [((1,), (512,)),((1,2,1), (512, 2, 512))])
def test_broadcast_elimination(shape1, shape2):
    t = Tester()
    a = np.random.normal(0, 1, shape1).astype(np.float16)
    b1 = np.random.normal(0, 1, shape2).astype(np.float16)
    b2 = np.random.normal(0, 1, shape2).astype(np.float16)
    b3 = np.random.normal(0, 1, shape2).astype(np.float16)
    x = t.load(a)
    y1 = t.load(b1)
    y2 = t.load(b2)
    y3 = t.load(b3)
    c1 = t.binary("Add", x, y1)
    c2 = t.binary("Add", x, y2)
    c3 = t.binary("Add", x, y3)
    t.store_expect(c1, a+b1)
    t.store_expect(c2, a+b2)
    t.store_expect(c3, a+b3)
    t.set_passes("CommonSubexpressionElimination")
    assert(t.run_check())

@pytest.mark.parametrize('shape1 ,shape2, shape3', [((1,), (512,), (512, 512))])
def test_two_broadcast_elimination(shape1, shape2, shape3):
    t = Tester()
    a = np.random.normal(0, 1, shape1).astype(np.float16)
    x = t.load(a)
    b1 = t.broadcast(x, shape2)
    b1 = t.broadcast(b1, shape3)
    b2 = t.broadcast(x, shape2)
    b2 = t.broadcast(b2, shape3)
    b3 = t.broadcast(x, shape2)
    b3 = t.broadcast(b3, shape3)
    t.store_expect(b1, np.broadcast_to(a, shape3))
    t.store_expect(b2, np.broadcast_to(a, shape3))
    t.store_expect(b3, np.broadcast_to(a, shape3))
    t.set_passes("CommonSubexpressionElimination")
    assert(t.run_check())

@pytest.mark.parametrize('shape1, shape2, shape3,', [((16,16,16,16),(1,3),(0,3))])
def test_reduce_elimination(shape1, shape2, shape3):
    t = Tester()
    a = np.random.normal(0, 1, shape1).astype(np.float32)
    x = t.load(a)
    c1 = t.reduce("sum", x, shape2, False)
    c2 = t.reduce("sum", x, shape3, False)
    t.store_expect(c1, np.sum(a, shape2, keepdims=False))
    t.store_expect(c2, np.sum(a, shape3, keepdims=False))
    t.set_passes("CommonSubexpressionElimination")
    assert(t.run_check())

@pytest.mark.parametrize('type1 ,type2', [(np.float32, np.float16)])
def test_cast_elimination(type1, type2):
    t = Tester()
    a = np.random.normal(0, 1, [32, 32]).astype(type1)
    x = t.load(a)
    b1 = t.cast(x, type2.__name__)
    b2 = t.cast(x, type2.__name__)
    t.store_expect(b1, a.astype(type2))
    t.store_expect(b2, a.astype(type2))
    t.set_passes("CommonSubexpressionElimination")
    assert(t.run_check())
