from mpi4py import MPI
import numpy as np
import os
import sys
from dvm.tester import Tester

np.random.seed(1)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

os.environ['DEVICE_ID'] = str(rank)
os.environ['RANK_SIZE'] = str(size)
print("==== [{}] start".format(rank))
t = Tester(rank_size=size)

size1 = 40*128*128*4
if len(sys.argv) > 1:
    size1 = int(sys.argv[1])

inputs = []
for i in range(size):
    inputs.append(np.abs(np.random.normal(0.1, 1, [size1]).astype(np.float16)))
expect = np.sqrt(inputs[0])
for i in range(1, size):
    expect += np.sqrt(inputs[i])

x1 = t.load(inputs[rank])
x2 = t.unary("Sqrt", x1)
x2 = t.allreduce(x2)
# x3 = t.broadcast(x2, [16, size1, 2])
x3 = t.unary("Abs", x2)

t.store_expect(x3, expect, 0.01)
# t.tile(0,0,39)
res = t.run_check(True)

comm.Barrier()
MPI.Finalize()

assert(res)