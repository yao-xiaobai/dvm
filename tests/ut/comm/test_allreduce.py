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
a = np.random.choice([True, False], [3, 4]).astype(np.float16)
b = np.random.choice([True, False], [3, 4]).astype(np.float16)
arg0 = t.load(a)
arg1 = t.load(b)
o0 = t.binary("Mul", arg0, arg1)
# o0 = t.allreduce(o0)  # TODO: implement allreduce
t.store(o0)
t.run()

comm.Barrier()
MPI.Finalize()