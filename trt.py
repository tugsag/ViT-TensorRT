# import torch_tensorrt
import torch
import torchmetrics
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from tqdm.auto import tqdm
import numpy as np

from model import ViT
from train import build_dataloaders



def load_model(model_path, device='cuda:0'):
    ## think about saving model state dict with parameters contained, make this easier
    model = ViT(10, block_num=8, img_size=32, patch_size=16, in_channels=3, embed_dim=128)
    state = torch.load(model_path)
    new_state = {k.replace('module.', ''): v for k, v in state.items()}  # hacky way to remove module prefix in layer names, comes from DataParallel
    model.load_state_dict(new_state)
    model.to(device).eval()

    return model

def compile_convert(model_path, device='cuda:0'):
    print('begin load')
    model = load_model(model_path, device=device)

    print('start compile')
    x = torch.randn((1, 3, 32, 32)).to(device)
    opt_model = torch_tensorrt.compile(
        model,
        backend="tensorrt"
    )
    opt_model(x)
    print('compiled')
    torch_tensorrt.save(opt_model, "trt_vit.ep", arg_inputs=torch_tensorrt.Input((1, 3, 32, 32)))


def convert_to_onnx(model_path, device='cuda:0'):
    model = load_model(model_path, device=device)

    x = torch.randn((2, 3, 32, 32)).to(device)

    onnx_model = torch.onnx.export(
            model, x,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
            # dynamic_shapes={'x': {0: 'batch_size'}},
            # dynamo=True
            external_data=False
    )

    onnx_model.save('raw_vit.onnx')

def pytorch_test(test_loader, model_path='raw_vit.pt', device='cuda:0'):
    model = load_model(model_path, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    metric = torchmetrics.classification.Accuracy(task='multiclass', num_classes=10).to(device)

    test_loss = 0
    with torch.inference_mode():
        for batch in tqdm(test_loader):
            inputs, targets = batch[0].to(device), batch[1].to(device)
            output = model(inputs)

            loss = loss_fn(output, targets)
            test_loss += loss.cpu().item()

            acc = metric(torch.argmax(torch.softmax(output, dim=1), dim=1), targets)
        
    print("loss: ", test_loss / len(test_loader))
    print("acc: ", metric.compute().cpu().item())

def trt_engine_test(test_loader, model_path='raw_vit.engine', batch_size=4096):
    metric = torchmetrics.classification.Accuracy(task='multiclass', num_classes=10)

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    with open(model_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    # for i in range(engine.num_io_tensors):
    #     name = engine.get_tensor_name(i)
    #     dtype = engine.get_tensor_dtype(name)
    #     shape = engine.get_tensor_shape(name)
    #     print(f"Tensor: {name}, Precision: {dtype}, Shape: {shape}")
    # for i in range(engine.num_io_tensors):
    #     name = engine.get_tensor_name(i)
    #     if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
    #         print(f"Engine Output Name: {name}, Shape: {engine.get_tensor_shape(name)}, Dtype: {engine.get_tensor_dtype(name)}")

    context = engine.create_execution_context()

    input_shape = (batch_size, 3, 32, 32)
    output_shape = (batch_size, 10)

    d_input = cuda.mem_alloc(int(np.prod(input_shape) * np.dtype(np.float32).itemsize))
    d_output = cuda.mem_alloc(int(np.prod(output_shape) * np.dtype(np.float32).itemsize))
    h_output = np.empty(output_shape, dtype=np.float32)

    for inputs, targets in tqdm(test_loader):
        actual_samples = targets.shape[0]  # final batch will be incomplete

        context.set_input_shape('input', (actual_samples, 3, 32, 32))

        cuda.memcpy_htod(d_input, inputs.numpy().astype(np.float32))

        context.execute_v2(bindings=[int(d_input), int(d_output)])

        cuda.memcpy_dtoh(h_output, d_output)

        # slicing is necessary since we copied max batch_size to cuda above; only want relevant items for metrics
        metric(torch.tensor(h_output[:actual_samples]).argmax(dim=1), targets)  

    print('acc: ', metric.compute())
    

if __name__ == '__main__':
    # convert_to_onnx('raw_vit.pt')
    import time

    train_loader, test_loader = build_dataloaders(distributed=False)

    start = time.time()
    pytorch_test(train_loader)
    print('torch: ', time.time() - start)

    start = time.time()
    trt_engine_test(train_loader)
    print('trt: ', time.time() - start)