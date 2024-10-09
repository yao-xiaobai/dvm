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
comm.Barrier()
a = np.ones([6, 256]).astype(np.float16) * (rank + 1)
arg0 = t.load(a)
o0 = t.allgather(arg0)  # TODO: implement allgather
# o0 = t.binary("Mul", arg0, arg1)
o1 = t.store(o0)
print("==== [{}] before run ====".format(rank))
t.run()
out = t.output(o1)
print(out.shape)
print(t.output(o1))
comm.Barrier()
MPI.Finalize()