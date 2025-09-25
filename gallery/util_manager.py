import os
from datetime import datetime
import pickle
import tvm
from tvm.relay import testing
from tvm.relay.testing.init import create_workload
from tvm import relay
import json

BUILD_MODE = ""

def get_network(name, batch_size, layout="NHWC", dtype="float32", num_classes=1000):
    """Get the symbol definition and random weight of a network"""

    # auto-scheduler prefers NHWC layout
    if layout == "NHWC":
        image_shape = (224, 224, 3)
    elif layout == "NCHW":
        image_shape = (3, 224, 224)
    else:
        raise ValueError("Invalid layout: " + layout)

    input_shape = (batch_size,) + image_shape
    output_shape = (batch_size, num_classes)

    if name.startswith("resnet_"):
        n_layer = int(name.split("_")[1])
        mod, params = testing.resnet.get_workload(
            num_layers=n_layer,
            batch_size=batch_size,
            layout=layout,
            dtype=dtype,
            image_shape=image_shape,
        )

    elif name.startswith("tiny_conv"):
        layer_n = int(name.split("_")[-1])
        net = testing.resnet.tiny_convnet_nhwc(layer_n=layer_n, batch_size=batch_size, num_classes=num_classes)        
        mod, params = create_workload(net)

    elif name.startswith("tiny_res"):
        net = testing.resnet.tiny_resnet_nhwc()
        mod, params = create_workload(net)

    elif name.startswith("resnet3d_"):
        n_layer = int(name.split("_")[1])
        mod, params = testing.resnet.get_workload(
            num_layers=n_layer,
            batch_size=batch_size,
            layout=layout,
            dtype=dtype,
            image_shape=image_shape,
        )
    elif name == "mobilenet":
        mod, params = testing.mobilenet.get_workload(
            batch_size=batch_size, layout=layout, dtype=dtype, image_shape=image_shape
        )
    elif name == "squeezenet_v1.1":
        assert layout == "NCHW", "squeezenet_v1.1 only supports NCHW layout"
        mod, params = testing.squeezenet.get_workload(
            version="1.1",
            batch_size=batch_size,
            dtype=dtype,
            image_shape=image_shape,
        )
    elif name == "inception_v3":
        input_shape = (batch_size, 3, 299, 299) if layout == "NCHW" else (batch_size, 299, 299, 3)
        mod, params = testing.inception_v3.get_workload(batch_size=batch_size, dtype=dtype)
    elif name == "mxnet":
        # an example for mxnet model
        from mxnet.gluon.model_zoo.vision import get_model

        assert layout == "NCHW"

        block = get_model("resnet18_v1", pretrained=True)
        mod, params = relay.frontend.from_mxnet(block, shape={"data": input_shape}, dtype=dtype)
        net = mod["main"]
        net = relay.Function(
            net.params, relay.nn.softmax(net.body), None, net.type_params, net.attrs
        )
        mod = tvm.IRModule.from_expr(net)

    return mod, params, input_shape, output_shape


def get_arg(parser):
    
    parser.add_argument("--network", type=str, help="Name of the network", default="tiny_conv_1")
    parser.add_argument("--batch_size", type=int, help="Batch size", default=1)
    parser.add_argument("--layout", type=str, help="Layout of the input data", default="NHWC")
    parser.add_argument("--timenow", type=str, help="Time string to identify the log file")
    args = parser.parse_args()

    return args


class PathManager:
    def __init__(self, get_pkl, task_type, network, input_shape, args):
        self.tvm_home = os.environ.get("TVM_HOME")
        self.gallery_path = f"{self.tvm_home}/gallery"
        self.task_type = task_type

        self.network = network
        self.inp_shape_str = str(input_shape).replace(" ", "")
        self.args = args

        self.get_pkl = get_pkl

        self.paths = {}
        self.dirs = {}

        self.get_dirs()
        self.get_paths()

        if BUILD_MODE == "debug":
            DebugManager.save_cur_info(task_type, network, self.inp_shape_str, self.timenow)


    def get_dirs(self):

        dirs = self.dirs
        dirs["json"] = f"{self.gallery_path}/logs_json/{self.task_type}-{self.network}"
        dirs["tsv"] = f"{self.gallery_path}/logs_tsv/{self.task_type}-{self.network}"
        os.makedirs(dirs["json"], exist_ok=True)
        os.makedirs(dirs["tsv"], exist_ok=True)


        if self.task_type == "multi":
            dirs["tasks"] = f"{self.gallery_path}/ansor_tasks_pkl"

            if self.get_pkl:
                os.makedirs(dirs["tasks"], exist_ok=True)
                self.paths["tasks"] = f"{dirs['tasks']}/{self.network}-{self.inp_shape_str}.pkl"



    def get_paths(self):

        paths = self.paths

        json_tmp = f"{self.dirs['json']}/{self.inp_shape_str}"
        tsv_tmp = f"{self.dirs['tsv']}/{self.inp_shape_str}"

        if self.args.timenow is not None:
            timenow = self.args.timenow
            paths["json"] = f"{json_tmp}-{timenow}.json"
            paths["tsv"] = f"{tsv_tmp}-{timenow}.tsv"
        else:
            timenow = datetime.now().strftime("%m%d_%H%M")
            paths["json"] = f"{json_tmp}-{timenow}.json"
            paths["tsv"] = f"{tsv_tmp}-{timenow}.tsv"
            self.timenow = timenow
        

        
    def use_json(self, json_path):
        self.paths["json"] = json_path


    def use_tasks_pkl(self):
        if os.path.exists(self.paths["tasks"]):
            print(f"Load tasks from {self.paths['tasks']}")
            with open(self.paths["tasks"], "rb") as f:
                tasks, task_weights = pickle.load(f)
            return tasks, task_weights
        else:
            return None
        
    def save_tasks_pkl(self, tasks, task_weights):
        with open(self.paths["tasks"], "wb") as f:
            pickle.dump((tasks, task_weights), f)


class DebugManager:
    def __init__(self):
        self.tvm_home = os.environ.get("TVM_HOME")
        self.gallery_path = f"{self.tvm_home}/gallery"
        self.debug_dir = f"{self.gallery_path}/debug_log"
        self.cur_debug_path = f"{self.debug_dir}/current.log"
        

    def debug_log_set(self, ppath, buildpath):
        
        if os.path.exists(self.cur_debug_path):
            import shutil

            # 예전 json 정보 읽고 복사
            if os.path.exists("/tmp/last_info.json"):
                with open(f"/tmp/last_info.json", "r") as f:
                    try:
                        last_info = json.load(f)
                        debug_log_dir = f"{self.gallery_path}/debug_log/{last_info['task_type']}-{last_info['network']}"
                        os.makedirs(debug_log_dir, exist_ok=True)
                        move_path = f"{debug_log_dir}/{last_info['input_shape']}-{last_info['timenow']}.log"
                        shutil.copy2(self.cur_debug_path, move_path)
                        open(self.cur_debug_path, "w").close()
                    except Exception as e:
                        print(e)
            
                
        print("PYTHONPATH=", ppath)
        print("TVM_LIBRARY_PATH=", buildpath)


    @staticmethod
    def save_cur_info(task_type, network, inp_shape_str, timenow):
        current_info = {
            "task_type": task_type,
            "network": network,
            "input_shape": inp_shape_str,
            "timenow": timenow
        }

        print("Save current info to /tmp/last_info.json")
        with open("/tmp/last_info.json", "w") as f:
            json.dump(current_info, f)