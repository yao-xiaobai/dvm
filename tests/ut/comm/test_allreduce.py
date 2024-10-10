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
a = np.full([3, 4], 16).astype(np.float16)
b = np.full([3, 4], 9).astype(np.float16)

if rank == 0:
    x1 = t.load(a)
else:
    x1 = t.load(b)
    

x2 = t.unary("Sqrt", x1)
x2 = t.allreduce(x2)  # TODO: implement allreduce
x3 = t.unary("Abs", x2)
x3 = t.store(x3)
t.run()
print("result [{}]".format(rank), t.output(x3))


comm.Barrier()
MPI.Finalize()