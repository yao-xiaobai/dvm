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

peermem_size = 209715200 #B
size1 = peermem_size // 2 + 1127
if len(sys.argv) > 1:
    size1 = int(sys.argv[1])


a = np.full([size1], rank**2).astype(np.float16)
x1 = t.load(a)
x2 = t.unary("Sqrt", x1)
x2 = t.allreduce(x2)
# x3 = t.broadcast(x2, [16, size1, 2])
x3 = t.unary("Abs", x2)

t.store_expect(x3, (size - 1) * size / 2)
# t.tile(0,0,40)
res = t.run_check(True)

comm.Barrier()
MPI.Finalize()

assert(res)