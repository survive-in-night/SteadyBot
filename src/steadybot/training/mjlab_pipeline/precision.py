import torch
from torch import nn
from torch.nn import functional as F


class ExportWeight(torch.autograd.Function):
    """Store INT8 weights in ONNX with one dequantization scale per output channel."""
    @staticmethod
    def forward(ctx, packed, scale):
        return packed.float() * scale[:, None]

    @staticmethod
    def symbolic(graph, packed, scale):
        zero = graph.op("Constant", value_t=torch.zeros(scale.type().sizes()[0], dtype=torch.int8))
        return graph.op("DequantizeLinear", packed, scale, zero, axis_i=0)


class PolicyLinear(nn.Linear):
    def refresh_int8(self):
        if self.cached_version == self.weight._version:
            return
        scale = self.weight.abs().amax(1).clamp_min(1e-7) / 127
        packed = (self.weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        if self.cached_version is None:
            self.cached_scale = scale
            self.cached_weight = packed
        else:
            # CUDA graph replay reads the original buffer addresses after each PPO update.
            self.cached_scale.copy_(scale)
            self.cached_weight.copy_(packed)
        self.cached_version = self.weight._version

    def forward(self, inputs):
        weight = self.weight
        rows = inputs.numel() // self.in_features
        if self.quantized:
            if self.packed is not None:
                weight = ExportWeight.apply(self.packed, self.scale)
            elif (self.hardware and inputs.is_cuda and not torch.is_grad_enabled()
                  and rows >= 32 and rows % 8 == 0):
                self.refresh_int8()
                activations = (inputs / self.step).round().clamp(-128, 127).to(torch.int8)
                matrix = activations.reshape(-1, self.in_features)
                result = torch._int_mm(matrix, self.cached_weight.t()).float() * (self.cached_scale * self.step)
                return result.view(*inputs.shape[:-1], self.out_features) + self.bias
            else:
                scale = weight.detach().abs().amax(1, keepdim=True).clamp_min(1e-7) / 127
                rounded = (weight.detach() / scale).round().clamp(-127, 127) * scale
                # Straight-through estimator: forward uses rounded weights, backward updates FP32 parameters.
                weight = weight + (rounded - weight.detach())
            inputs = torch.fake_quantize_per_tensor_affine(inputs.float(), self.step, 0, -128, 127)
        if self.mixed and inputs.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                return F.linear(inputs, weight, self.bias).float()
        return F.linear(inputs, weight, self.bias)


def configure_precision(model, precision="fp32", quantization="none", inference_backend="torch", export=False):
    for name, layer in model.named_modules():
        if not isinstance(layer, nn.Linear):
            continue
        # Preserve parameter identities because PPO already owns the optimizer.
        layer.__class__ = PolicyLinear
        layer.mixed = precision == "bf16"
        layer.quantized = quantization == "int8"
        layer.hardware = inference_backend == "int8" and layer.in_features % 16 == 0 and layer.out_features % 16 == 0
        layer.step = (32. if name == "embedding.0" else 6.) / 127
        layer.packed = None
        layer.cached_version = None
        if export and layer.quantized:
            weight = layer.weight.detach()
            layer.scale = weight.abs().amax(1).clamp_min(1e-7) / 127
            layer.packed = (weight / layer.scale[:, None]).round().clamp(-127, 127).to(torch.int8)
