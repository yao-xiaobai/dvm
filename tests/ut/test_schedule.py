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
    assert(t.run_check())
