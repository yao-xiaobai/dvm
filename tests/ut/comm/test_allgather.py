# test functionality of allgather. Not a final version of test file
import numpy as np
import os
import sys
from dvm.tester import Tester
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
np.random.seed(1)

t = Tester(comm=comm)
inputs = []
for i in range(size):
    inputs.append((np.random.random((3, 1024))).astype(np.float16))
    print("input ", i, ":", inputs[i])
expect = np.concatenate(inputs, axis=0)
print("expect: ", expect)

x1 = t.load(inputs[rank])
x2 = t.allgather(x1)
out = t.store(x2)
# t.run()
# print(t.output(out))
t.store_expect(x2, expect, 0.01)
assert(t.run_check(True))