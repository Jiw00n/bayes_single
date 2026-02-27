#!/bin/bash


for select_type in "all" "top-1" "top-3" "top-5" "top-6" "top-7" "top-8" "random-1" "random-3" "random-5" "random-6" "random-7" "random-8"
do
    json_file="/root/work/tvm-ansor/gallery/logs_json/multi-resnet_18/resnet_18-B1.json"
    # log_file="/root/work/tvm-ansor/gallery/e2e_latency_csv/log_e2e_${select_type}_latency_compare-resnet_18-B1.log"
    # python -u e2eLatencyCompare.py --json ${json_file} --select ${select_type} 2>&1 | tee ${log_file}
    python -u e2eLatencyCompare.py --json ${json_file} --select ${select_type}
done