import numpy as np
import dvm
import pytest
from dvm.tester import Tester


@pytest.mark.mix
@pytest.mark.skipif(dvm.device.arch() == "AscendC100", reason="matmul not support 910a")
@pytest.mark.parametrize('trans', [[False, False], [False, True], [True, False], [True, True]])
def test_matmul(trans):
    t = Tester("mix")
    g0 = np.random.normal(0, 1, [1024, 1024]).astype(np.float16)
    g1 = np.random.normal(0, 1, [1024, 1024]).astype(np.float16)
    expect = np.matmul(g0 if not trans[0] else g0.transpose(), g1 if not trans[1] else g1.transpose())
    a = t.load(g0)
    b = t.load(g1)
    c = t.matmul(a, b, trans[0], trans[1])
    t.store_expect(c, expect)
    assert (t.run_check())

@pytest.mark.skipif(dvm.device.arch() == "AscendC100", reason="matmul not support 910a")
@pytest.mark.parametrize('trans, shape_a, shape_b', [
                                                    ([False, False], [15, 16], [16, 15]),
                                                    ([False, False], [256, 592], [592, 256]),
                                                    ([True, False], [592, 256], [592, 256]),
                                                    ([True, False], [16, 15], [16, 16]),
                                                    ([False, False], [512, 128], [128, 160]),
                                                    ([False, False], [490, 128], [128, 128]),
                                                    ([True, False], [128, 490], [128, 128]),
                                                    ([False, False], [256, 128], [128, 230]),
                                                    ([False, True], [256, 128], [230, 128]),
                                                    ([True, True], [128, 1200], [1100, 128]),
                                                    ([False, True], [1200, 128], [1100, 128]),
                                                    ([False, False], [1200, 128], [128, 1100]),
                                                    ([True, True], [200, 1200], [1100, 200]),
                                                    ])
def test_matmul_unalign(trans, shape_a, shape_b):
    t = Tester("mix")
    g0 = np.random.normal(0, 1, shape_a).astype(np.float16)
    g1 = np.random.normal(0, 1, shape_b).astype(np.float16)
    expect = np.matmul(g0 if not trans[0] else g0.transpose(), g1 if not trans[1] else g1.transpose())
    a = t.load(g0)
    b = t.load(g1)
    c = t.matmul(a, b, trans[0], trans[1])
    t.store_expect(c, expect)
    assert (t.run_check(True))