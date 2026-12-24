#!/bin/bash
# Wait for a free job slot (user limit = 2 concurrent), then run ramen pipeline once.
sleep 600   # let the two primary jobs establish first
while [ "$(squeue -h -u cseanonymous | wc -l)" -ge 2 ]; do sleep 180; done
exec srun -p a100 --qos=a100 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=40:00:00 bash ~/cs308/code/stage3_train.sh ramen 6010
