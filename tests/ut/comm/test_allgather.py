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
a = np.ones([2, 128* 48]).astype(np.float16) * (rank + 1)
# b = np.ones([1, 24]).astype(np.float16) * (rank + 1)
arg0 = t.load(a)
o0 = t.copy(arg0)
o1 = t.allgather(o0)  # TODO: implement allgather
o2 = t.copy(o1)
o3 = t.store(o2)
print("==== [{}] before run ====".format(rank))
t.run()
out = t.output(o3)
print(out.shape)
print(t.output(o3))
comm.Barrier()
MPI.Finalize()