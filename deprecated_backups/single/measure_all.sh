#!/bin/bash

# ===================================

# TYPE="single"
# TYPE="multi"
network="tiny_conv_1"
batch_size=1
# layout="NHWC"

input_shape="(${batch_size},32,32,3)"  # NHWC

# ===================================





for TYPE in "multi"
# for TYPE in "multi" "single"
do

case "${TYPE}" in
  single) py_file="cuda_singletask.py" ;;
  multi)  py_file="tune_network_cuda.py" ;;
  *) echo "Invalid type. Use 'single' or 'multi'." ; exit 1 ;;
esac

  # for network in "tiny_conv_1" "tiny_conv_2" "tiny_conv_3"
  for i in {1}
  do
    ts="$(date '+%m%d_%H%M')"
    log_dir="logs/release/${TYPE}-${network}"
    logs="${log_dir}/${input_shape}-${ts}.log"
    mkdir -p $log_dir
    python -u ${py_file} \
        --network ${network} \
        --batch_size ${batch_size} \
        --timenow ${ts} 2>&1 | tee ${logs}
  done
done

# python -u tune_network_cuda.py --network resnet_18  2>&1 | tee logs/multi_resnet_18/resnet_18-b1-${ts}.log