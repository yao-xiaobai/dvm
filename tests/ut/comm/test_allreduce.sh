#!/bin/bash
set -e

shapes=(32 9 156 129 640 6400 64232 3123 343535 222 21313 22 23445 129 130)

for shape in "${shapes[@]}"
do
    echo "Running with shape: $shape"
    mpiexec -n 4 -- python test_allreduce.py "$shape" > /dev/null
done

echo "All shape pass!"


shapes=(104857612 109857612 304857611)

for shape in "${shapes[@]}"
do
    echo "Running with big shape: $shape"
    mpiexec -n 4 -- python test_allreduce_big.py "$shape" > /dev/null
done

echo "All big shape pass!"