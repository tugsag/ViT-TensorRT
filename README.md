# ViT TensorRT

This is a small testing ground for building, training, and optimizing a vision transformer on CIFAR10 imagery

## What this repo does:
1. **Scalable Training**: Boilerplate code for scratch-built ViT models, integrated with **HuggingFace Accelerate** and **Torch DDP** for multi-GPU scaling
2. **Robust ONNX Export**: Custom export logic to handle Dynamic Batch Dimensions, enabling variable inference batch sizes (1 to 4096) without engine rebuilds
3. **Graph Surgery**: Fixed common DDP/Accelerate output issues concerning weights and comp graph


## Build Specs
* FP16
    * ```trtexec --onnx=model.onnx --saveEngine=model.engine --fp16 --minShapes=input:1x3x32x32 --optShapes=input:4096x3x32x32 --maxShapes=input:4096x3x32x32```
* Int8 calibration: build entropy calibration with reprentative 500-image dataset to generate calib.cache
    * ```trtexec --onnx=model.onnx --saveEngine=model.engine --int8 --calib=path/to/calib.cache --minShapes=input:1x3x32x32 --optShapes=input:4096x3x32x32 --maxShapes=input:4096x3x32x3```

Precision | Throughput Gain | Accuracy Loss | Build Complexity|
|:---|:---|:---|:---|
PyTorch (FP32)	| 1.0x | (Baseline)	| 0.0%	N/A |
TensorRT (FP16)	| ~1.1x |	-0.1%	| Low (Static/Dynamic) |
TensorRT (INT8)	| ~1.25x |	-2.5%	| High (Requires Calibration) |

## Project Scope
1. **Accuracy**: This repo focuses on relative performance (ensuring the engine matches the model) rather than achieving SOTA CIFAR-10 accuracy.
2. **Artifacts**: Weights and raw datasets are not included.