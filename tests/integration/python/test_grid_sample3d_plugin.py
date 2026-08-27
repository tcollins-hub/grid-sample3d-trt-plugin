import ctypes
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
import torch.nn.functional as F
from cuda import cudart


class OutputAllocator(trt.IOutputAllocator):

    def __init__(self):
        trt.IOutputAllocator.__init__(self)
        self.buffers = {}
        self.shapes = {}

    def reallocate_output(self, tensor_name, memory, size, alignment):
        ptr = cudart.cudaMalloc(size)[1]
        self.buffers[tensor_name] = ptr
        return ptr

    def notify_shape(self, tensor_name, shape):
        self.shapes[tensor_name] = tuple(shape)


def load_plugin(logger: trt.Logger):
    plugin_path = Path(__file__).resolve().parents[3] / "build-trt" / "libgrid_sample_3d_plugin.so"
    ctypes.CDLL(str(plugin_path), mode=ctypes.RTLD_GLOBAL)
    trt.init_libnvinfer_plugins(logger, "")
    registry = trt.get_plugin_registry()
    creator = registry.get_creator("GridSample3D", "1", "")
    if creator is None:
        raise RuntimeError("GridSample3D plugin creator not registered")

    fields = [
        trt.PluginField("interpolation_mode", np.array([1], np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("padding_mode", np.array([1], np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("align_corners", np.array([1], np.int32), trt.PluginFieldType.INT32),
    ]
    return creator.create_plugin("grid_sample_3d", trt.PluginFieldCollection(fields))


def make_engine(logger, plugin, input_shape, grid_shape, precision="float32"):
    builder = trt.Builder(logger)
    network = builder.create_network()
    config = builder.create_builder_config()
    runtime = trt.Runtime(logger)

    if precision == "float32":
        input_layer = network.add_input("input", trt.float32, input_shape)
        grid_layer = network.add_input("grid", trt.float32, grid_shape)
    elif precision == "float16":
        input_layer = network.add_input("input", trt.float16, input_shape)
        grid_layer = network.add_input("grid", trt.float16, grid_shape)
    else:
        raise ValueError(f"unsupported precision: {precision}")

    output = network.add_plugin_v2([input_layer, grid_layer], plugin).get_output(0)
    network.mark_output(output)

    engine_blob = builder.build_serialized_network(network, config)
    return runtime.deserialize_cuda_engine(engine_blob)


def inference(engine, context, inputs):
    input_buffers = {}
    for index in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(tensor_name) != trt.TensorIOMode.INPUT:
            continue

        array = np.ascontiguousarray(inputs[tensor_name].astype(trt.nptype(engine.get_tensor_dtype(tensor_name))))
        _, ptr = cudart.cudaMalloc(array.nbytes)
        input_buffers[tensor_name] = ptr
        cudart.cudaMemcpy(ptr, array.ctypes.data, array.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
        context.set_input_shape(tensor_name, array.shape)
        context.set_tensor_address(tensor_name, ptr)

    output_allocator = OutputAllocator()
    for index in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.OUTPUT:
            context.set_output_allocator(tensor_name, output_allocator)

    context.execute_async_v3(0)

    outputs = {}
    for tensor_name, ptr in output_allocator.buffers.items():
        shape = output_allocator.shapes[tensor_name]
        dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(tensor_name)))
        host = np.empty(shape, dtype=dtype)
        cudart.cudaMemcpy(host.ctypes.data, ptr, host.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
        outputs[tensor_name] = host

    for ptr in input_buffers.values():
        cudart.cudaFree(ptr)
    for ptr in output_allocator.buffers.values():
        cudart.cudaFree(ptr)

    return outputs


def test_plugin_engine_parity():
    logger = trt.Logger(trt.Logger.WARNING)
    plugin = load_plugin(logger)

    input_shape = (1, 2, 2, 2, 2)
    grid_shape = (1, 1, 1, 2, 3)

    input_tensor = torch.tensor(
        [[[[[0.0, 1.0], [10.0, 11.0]], [[100.0, 101.0], [110.0, 111.0]]],
          [[[200.0, 201.0], [210.0, 211.0]], [[300.0, 301.0], [310.0, 311.0]]]]],
        dtype=torch.float32,
    )
    grid_tensor = torch.tensor([[[[[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]]]], dtype=torch.float32)

    reference = F.grid_sample(input_tensor, grid_tensor, align_corners=True, mode="nearest", padding_mode="border")
    engine = make_engine(logger, plugin, input_shape, grid_shape, "float32")
    context = engine.create_execution_context()
    outputs = inference(engine, context, {"input": input_tensor.numpy(), "grid": grid_tensor.numpy()})

    output = next(iter(outputs.values()))
    np.testing.assert_allclose(output, reference.numpy(), rtol=0.0, atol=0.0)


def test_plugin_engine_parity_float16():
        logger = trt.Logger(trt.Logger.WARNING)
        plugin = load_plugin(logger)

        input_shape = (1, 2, 2, 2, 2)
        grid_shape = (1, 1, 1, 2, 3)

        input_tensor = torch.tensor(
                [[[[[0.0, 1.0], [10.0, 11.0]], [[100.0, 101.0], [110.0, 111.0]]],
                    [[[200.0, 201.0], [210.0, 211.0]], [[300.0, 301.0], [310.0, 311.0]]]]],
                dtype=torch.float16,
        )
        grid_tensor = torch.tensor([[[[[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]]]], dtype=torch.float16)

        reference = F.grid_sample(input_tensor.float(), grid_tensor.float(), align_corners=True, mode="nearest", padding_mode="border").to(torch.float16)
        engine = make_engine(logger, plugin, input_shape, grid_shape, "float16")
        context = engine.create_execution_context()
        outputs = inference(engine, context, {"input": input_tensor.numpy(), "grid": grid_tensor.numpy()})

        output = next(iter(outputs.values()))
        np.testing.assert_allclose(output, reference.numpy(), rtol=0.0, atol=1e-3)
