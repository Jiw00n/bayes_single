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



def run_tasks(log_file, tasks, task_weights, dev, selected_tasks_idx=None):
    tasks_costs = [0] * len(tasks)


    fail_cnt = 0
    # 처음에는 모든 task 실행해서 cost 수집
    for i, task in enumerate(tasks):
        if selected_tasks_idx is not None and i not in selected_tasks_idx:
            continue
        while True:
            try:
                sch, tensors = task.apply_best(log_file)
                lo = tvm.lower(sch, tensors, name=f"default{i}", simple_mode=True)
                rt_mod = tvm.build(lo, target=target)
                tensors_nd = []
                for tensor in tensors:
                    shape = tuple(int(s) for s in tensor.shape)
                    tensors_nd.append(tvm.nd.array((np.random.uniform(size=shape)).astype("float32"), dev))
                evaluator = rt_mod.time_evaluator(f'default{i}', dev, repeat=3, min_repeat_ms=500)
                task_res = evaluator(*tensors_nd).mean
                res = task_res * np.float64(task_weights[i])
                # print(f"{i+1}/{len(tasks)} latency (s) : {res:.8f} * {task_weights[i]} = {res:.8f}")
                tasks_costs[i] = res
                break
            except Exception as e:
                print("Error during building the task.")
                fail_cnt += 1
                if fail_cnt >= 10:
                    return task.workload_key



        # 메모리 정리
        for t in tensors_nd:
            del t
        del evaluator  # evaluator 객체 정리
        del rt_mod     # TVM 런타임 모듈 정리
        del sch, tensors, lo  # 스케줄 및 중간 객체들 정리
        tensors_nd = None
        evaluator = None
        rt_mod = None
        sch = tensors = lo = None
        
        try:
            dev.sync()
            # CUDA 메모리 강제 정리
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass
        gc.collect()
        
    
    
    # print("all tasks_costs:", tasks_costs)
    tasks_total_cost = sum(tasks_costs)*1000
    return tasks_total_cost



import pandas as pd




np.random.seed(0)
dev = tvm.device(str(target), 0)
data_tvm = tvm.nd.array(tvm.nd.array((np.random.uniform(size=input_shape)).astype(dtype)), dev)

# state 랜덤으로 선택
# all, random-n, top-n
select_type = args.select

exp_results = []

tasks_info = {}
for task in tasks:
    tasks_info[task.workload_key] = task.desc
records, selected_diffs = path_manager.load_rec(tasks_info, select_type)
selected_tasks_idx = []
for t_idx, task in enumerate(tasks):
    if task.workload_key in selected_diffs:
        selected_tasks_idx.append(t_idx)


all_best = True
expr_trial = 30

csv_path = f"e2e_latency_csv/all_best/e2e_{select_type}_latency_compare-{network}-B{batch_size}.csv"

for cnt in range(expr_trial):

    fail = True
    while fail:
        print(f"\n===== Experiment {cnt+1} =====")

        tmp_json_path, rec_costs, selected_rec_cost = path_manager.random_sch(tasks_info, rec=(records, selected_diffs))

        for i, weight in enumerate(task_weights):
            rec_costs[i] = rec_costs[i] * weight
        rec_cost = sum(rec_costs) * 1000
        # print(f"Recorded cost (ms) : {rec_cost:.4f}")

        # if cnt == 0:
        # print("Run all tasks...")
        # tasks_total_cost, init_tasks_costs = run_tasks(tmp_json_path, tasks, task_weights, target)
        # print(f"Tasks total cost (ms) : {tasks_total_cost:.4f}")

        if all_best:
            tmp_json_path = paths["json"]
        # else:
        tasks_total_cost = run_tasks(tmp_json_path, tasks, task_weights, dev, selected_tasks_idx=selected_tasks_idx)
        if isinstance(tasks_total_cost, str):
            print("Too many failures. Retry experiment.")
            fail_task_wk = tasks_total_cost
            continue
        # print(f"Tasks total cost (ms) : {tasks_total_cost:.4f}")
        print(f"Selected Tasks total cost (ms) : {tasks_total_cost:.4f}")
        fail = False

    

    
        
    # tmp_json_path, rec_costs = path_manager.random_sch_sel(workload_keys)
    # tasks_cost = run_tasks(tmp_json_path, tasks, task_weights, target)

    
    # breakpoint()
    
    # print("Compile...")
    with auto_scheduler.ApplyHistoryBest(tmp_json_path):
        with tvm.transform.PassContext(opt_level=3, config={"relay.backend.use_auto_scheduler": True}):
            lib = relay.build(mod, target=target, params=params)


    
    module = graph_executor.GraphModule(lib["default"](dev))

    
    module.set_input("data", data_tvm)

    # print(module.benchmark(dev, repeat=3, min_repeat_ms=500))



    # Graph run
    run_eval = module.module.time_evaluator("run", dev, min_repeat_ms=500, repeat=3)    # graphexecutor에서는 "run"이 함수 이름
    e2e_costs = run_eval().mean * 1000
    print(f"E2E costs (ms) : {e2e_costs:.4f}")


    
    # exp_results.append({"Recorded": rec_cost, "Tasks": tasks_total_cost, "E2E": e2e_costs, "Selected_rec_cost": selected_rec_cost,})
    # exp_results.append({"Tasks": tasks_total_cost, "E2E": e2e_costs, "Delta tasks" : Delta_tasks, "Delta E2E": Delta_e2e, "Delta diff": Delta_tasks - Delta_e2e,})
    exp_results.append({"Tasks": tasks_total_cost, "E2E": e2e_costs})

    results_df = pd.DataFrame(exp_results)

    if cnt == 0:
        Delta_tasks = 0.0
        Delta_e2e = 0.0
    else:
        results_df['Delta tasks'] = results_df['Tasks'].diff().fillna(0)
        results_df['Delta E2E'] = results_df['E2E'].diff().fillna(0)
    print(f"Delta Tasks cost (ms) : {results_df['Delta tasks']:.4f}")
    print(f"Delta E2E cost (ms) : {results_df['Delta E2E']:.4f}")


    # 메모리 정리
    
    del run_eval     # evaluator 정리
    del module       # GraphModule 정리
    del lib          # 컴파일된 라이브러리 정리
    run_eval = module = lib = None
    
    try:
        dev.sync()
        # CUDA 메모리 강제 정리
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except:
        pass
    gc.collect()



    results_df.to_csv(csv_path, index=False)