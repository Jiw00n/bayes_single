# End-to-End랑 Task 각 실행이랑 비교



import os, gc
ppath = os.environ.get("PYTHONPATH")
buildpath = os.environ.get("TVM_LIBRARY_PATH")
gdb_mode = os.environ.get("TVM_GDB_MODE")

# breakpoint()
import util_manager
if gdb_mode == "1":
    gdb_manager = util_manager.GDBManager()
    gdb_manager.gdb_log_set()

print("PYTHONPATH=", ppath)
print("TVM_LIBRARY_PATH=", buildpath)

if buildpath.endswith("build"):
    print("Debug mode")
elif buildpath.endswith("release"):
    print("Release mode")
else:
    AssertionError("Set Environment release/debug")

import numpy as np
from util_manager import PathManager, get_network, get_arg
import tvm
from tvm import relay, auto_scheduler
from tvm.contrib import graph_executor


import pickle






import argparse
parser = argparse.ArgumentParser(description="Ansor CUDA - Multiple Task Tuning")
args = get_arg(parser)


network = args.network
batch_size = args.batch_size
layout = args.layout
dtype = "float32"

# tiny_conv_1, tiny_res, resnet_18, resnet_50
network = "resnet_18"
batch_size = 1
# layout = "NHWC"
task_type = "multi"

target = tvm.target.Target("cuda")


get_pkl = True




print("Extract tasks...")

mod, params, input_shape, output_shape = get_network(network, batch_size, layout, dtype=dtype)
# print(mod)

path_manager = PathManager(get_pkl=get_pkl, task_type=task_type, 
                           network=network, input_shape=input_shape, args=args, gdb_mode=gdb_mode)
paths = path_manager.paths

# other_json = "/root/work/tvm-ansor/gallery/logs_json/multi-tiny_conv_1/(1,224,224,3)-0922_1117.json"
# path_manager.use_json(other_json)



if get_pkl:
    task_pack = path_manager.use_tasks_pkl()
    if task_pack is None:
        tasks, task_weights = auto_scheduler.extract_tasks(mod["main"], params, target)
        path_manager.save_tasks_pkl(tasks, task_weights)
    else:
        tasks, task_weights = task_pack
else:
    tasks, task_weights = auto_scheduler.extract_tasks(mod["main"], params, target)

for idx, task in enumerate(tasks):
    print("%d * Task %d  (%s : %s)" % (task_weights[idx], idx, task.desc, task.workload_key))
    # print(task.compute_dag)




print("Using json path:", paths["json"])

def run_tuning():
    print("Begin tuning...")
    measure_ctx = auto_scheduler.LocalRPCMeasureContext(repeat=3, min_repeat_ms=300, timeout=10)
    

    tuner = auto_scheduler.TaskScheduler(tasks, task_weights, tsv_log_path=paths["tsv"])
    tune_option = auto_scheduler.TuningOptions(
        num_measure_trials=2000,  # change this to 20000 to achieve the best performance
        runner=measure_ctx.runner,
        measure_callbacks=[auto_scheduler.RecordToFile(paths["json"])],
    )
    # breakpoint()

    tuner.tune(tune_option)


# run_tuning()




import pandas as pd




np.random.seed(0)
dev = tvm.device(str(target), 0)
data_tvm = tvm.nd.array(tvm.nd.array((np.random.uniform(size=input_shape)).astype(dtype)), dev)




tasks_info = {}
for task in tasks:
    tasks_info[task.workload_key] = task.desc

sch_selector = util_manager.ScheduleSelector(tasks_info, path_manager)

records = sch_selector.load_rec_only_high(percent=0.05)  # 상위 n%만 사용
# breakpoint()

all_best = True
max_expr_trial = 10000

csv_path = f"e2e_better/e2e_latency-{network}-B{batch_size}.csv"

exp_results = []
# schedule_indices = [0] * len(tasks)

if os.path.exists(csv_path):
    old_df = pd.read_csv(csv_path)
    exp_results = old_df.to_dict('records')

for cnt in range(max_expr_trial):

    print(f"\n===== Experiment {cnt+1} =====")

    # 첫 번째는 기존 best
    if exp_results == []:
        print("Using best schedules...")
        best = "true"
        # tmp_json_path, selected_total_cost, line_indices = sch_selector.random_look4_better(records, best=True)
        tmp_json_path, selected_total_cost, line_indices = sch_selector.all_look4_better(records, cnt)
    else:
        best = None
        # tmp_json_path, selected_total_cost, line_indices = sch_selector.random_look4_better(records, seen=exp_results)
        
        tmp_json_path, selected_total_cost, line_indices = sch_selector.all_look4_better(records, cnt)

    with auto_scheduler.ApplyHistoryBest(tmp_json_path):
        with tvm.transform.PassContext(opt_level=3, config={"relay.backend.use_auto_scheduler": True}):
            lib = relay.build(mod, target=target, params=params)


    
    module = graph_executor.GraphModule(lib["default"](dev))
    module.set_input("data", data_tvm)
    e2e_cost = float(module.benchmark(dev, repeat=10, min_repeat_ms=500).mean * 1000)
    print(f"E2E costs (ms) : {e2e_cost:.4f}")

    
    exp_results.append({"E2E_cost": e2e_cost, "Recorded_cost": selected_total_cost, "Line_indices" : line_indices, "Best_used": best, "3p" : True})

    results_df = pd.DataFrame(exp_results)



    # 메모리 정리
    
    del module       # GraphModule 정리
    del lib          # 컴파일된 라이브러리 정리
    module = lib = None
    
    try:
        dev.sync()
        # CUDA 메모리 강제 정리
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except:
        pass
    gc.collect()



    results_df.to_csv(csv_path, mode='w', header=True)