# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import os
import pytest

def is_in_mpi_environment():
    mpi_env_vars = [
        "OMPI_COMM_WORLD_SIZE",
        "OMPI_COMM_WORLD_RANK",
        "PMI_SIZE",
        "PMI_RANK",
    ]
    for var in mpi_env_vars:
        if var in os.environ:
            return True
    return False

@pytest.fixture(scope="session", autouse=True)
def comm():
    if is_in_mpi_environment():
        from mpi4py import MPI
        yield MPI.COMM_WORLD
        MPI.Finalize()
    else:
        from dvm.tester import HcclScope
        with HcclScope():
            yield None
