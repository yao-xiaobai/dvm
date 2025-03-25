import numpy as np
from dvm.tester import Tester
from mpi4py import MPI

# communicator
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# input data
input_shape = [512, 2560]
input = np.random.normal(0, 0.1, input_shape).astype(np.float32)
mpi_res = np.zeros([input_shape[0] * size, input_shape[1]], dtype=np.float32)
comm.Allgather([input, MPI.FLOAT], [mpi_res, MPI.FLOAT])
print(mpi_res)

t = Tester(comm=comm, ker_type="hccl")
x1 = t.load(input)
x2 = t.allgather(x1)
x3 = t.store_expect(x2, mpi_res)
print(t.run_check())
