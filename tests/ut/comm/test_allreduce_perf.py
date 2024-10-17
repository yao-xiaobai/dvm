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

size1 = 16384*3072

print("shape size: ", size1)
a = np.full([size1], rank**2).astype(np.float16)

# a2 = np.full([size1], rank**2).astype(np.float16)
# a3 = np.full([size1], rank**2).astype(np.float16)
# a4 = np.full([size1], rank**2).astype(np.float16)
# a5 = np.full([size1], rank**2).astype(np.float16)


x1 = t.load(a)
x2 = t.unary("Sqrt", x1)
# for i in range(50):
#     x2 = t.unary("Sqrt", x2)
x5 = t.allreduce(x2)

# x3 = t.store(x2)
# x4 = t.load(a2)
# x5 = t.binary("Add", x2, x4)
# x4 = t.load(a3)
# x5 = t.binary("Add", x5, x4)
# x4 = t.load(a4)
# x5 = t.binary("Add", x5, x4)


# x3 = t.broadcast(x2, [16, size1, 2])
x10 = t.unary("Sqrt", x5)
# for i in range(50):
    # x10 = t.unary("Sqrt", x10)
t.store(x10)
# t.tile(0,0,4)
# t.run(True)
print(t.run_perf())

# print(t.das())
# print(t.dump())
comm.Barrier()
MPI.Finalize()