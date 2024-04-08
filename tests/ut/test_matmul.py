import numpy as np
import dvm
import pytest
from dvm.tester import Tester

@pytest.mark.skipif(dvm.device.arch() == "AscendC100", reason = "matmul not support 910a")
def test_matmul_1024x1024():
    t = Tester("mix")
    g0 = np.random.random([1024, 1024]).astype(np.float16)
    g1 = np.random.random([1024, 1024]).astype(np.float16)
    a = t.load(g0)
    b = t.load(g1)
    c = t.matmul(a, b, False, False)
    t.store_expect(c, np.matmul(g0, g1))
    assert(t.run_check(True))

