#!/bin/bash



# ===================================

# TYPE="single"
TYPE="multi"
network="tiny_conv_1"
batch_size=1
layout="NHWC"

# ===================================



case "${TYPE}" in
  single) py_file="cuda_singletask.py" ;;
  multi)  py_file="tune_network_cuda.py" ;;
  *) echo "Invalid type. Use 'single' or 'multi'." ; exit 1 ;;
esac


logs_overall="logs_overall/${TYPE}_${network}/${TYPE}_${network}-b${batch_size}-${ts}.log"

mkdir -p "logs_overall/${TYPE}_${network}"

else
    python ${py_file} \
        --network ${network} \
        --batch_size ${batch_size} \
        --layout ${layout} 2>&1 | tee ${logs_overall}
fi