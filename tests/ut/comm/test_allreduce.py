from mpi4py import MPI
import numpy as np
import os
from dvm.tester import Tester
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

os.environ['DEVICE_ID'] = str(rank)
os.environ['RANK_SIZE'] = str(size)
print("==== [{}] start".format(rank))
t = Tester(rank_size=size)
a = np.full([40*128*128], rank**2).astype(np.float16)

x1 = t.load(a)
x2 = t.unary("Sqrt", x1)
x2 = t.allreduce(x2)
x3 = t.unary("Abs", x2)
t.store_expect(x3, size * (size - 1) / 2)
t.run_check(True)


comm.Barrier()
MPI.Finalize()