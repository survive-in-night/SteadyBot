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


class ExportTanh(nn.Tanh):
    """Match rounding before the next INT8 activation quantizer."""
    def forward(self, inputs):
        x = inputs.double().clamp(-20, 20)
        return (2. / (1. + (-2. * x).exp()) - 1.).float()


class ExportNorm(nn.LayerNorm):
    """Keep reduction order from moving activations across INT8 boundaries."""
    def forward(self, inputs):
        x = inputs.double()
        centered = x - x.mean(-1, keepdim=True)
        normalized = centered / (centered.square().mean(-1, keepdim=True) + self.eps).sqrt()
        return (normalized * self.weight.double() + self.bias.double()).float()


class _ReplayLinear(torch.autograd.Function):
    """Differentiate the BF16 surrogate without computing its discarded output."""

    @staticmethod
    def forward(ctx, inputs, weight, result):
        ctx.save_for_backward(inputs.bfloat16(), weight.bfloat16())
        return result

    @staticmethod
    def backward(ctx, grad):
        inputs, weight = ctx.saved_tensors
        dy = grad.reshape(-1, weight.shape[0]).bfloat16()
        dx = (dy @ weight).view_as(inputs) if ctx.needs_input_grad[0] else None
        dw = dy.t() @ inputs.reshape(-1, weight.shape[1])
        return dx, dw, None


class PolicyLinear(nn.Linear):
    def refresh_int8(self):
        if self.cached_version == self.weight._version:
            return
        scale = self.weight.abs().amax(1).clamp_min(1e-7) / 127
        packed = (self.weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        if self.pad_out:
            packed = F.pad(packed, (0, 0, 0, self.pad_out))
        if self.cached_version is None:
            self.cached_scale = scale
            self.cached_weight = packed
        else:
            # CUDA graph replay reads the original buffer addresses after each PPO update.
            # Rollout can allocate these graph-bound buffers in inference mode.
            # BC burn-in refreshes them again between optimizer windows.
            with torch.inference_mode():
                self.cached_scale.copy_(scale)
                self.cached_weight.copy_(packed)
        self.cached_version = self.weight._version

    def forward(self, inputs):
        weight = self.weight
        rows = inputs.numel() // self.in_features
        replay_value = None
        # Narrow GQA and token projections cannot use _int_mm. Accumulate
        # integer-valued products in FP32 before applying the output scales.
        if (self.match_rollout and self.quantized and inputs.is_cuda and self.packed is None
                and not (self.hardware and rows>=32 and rows%8==0)):
            with torch.no_grad():
                scale=weight.abs().amax(1,keepdim=True).clamp_min(1e-7)/127
                w=(weight/scale).round().clamp(-127,127)
                x=(inputs.float()/self.step).round().clamp(-128,127)
                replay_value=F.linear(x,w)*(scale.flatten()*self.step)
                if self.bias is not None:
                    replay_value=replay_value+self.bias

            if not torch.is_grad_enabled():
                return replay_value
        if self.quantized:
            if self.packed is not None and self.precise_export:
                # Accumulate integer-valued products before applying channel
                # scales, as in the GPU rollout. Scaling each weight first can
                # change rounding at the next recurrent quantization boundary.
                # Explicit Round preserves the integer domain and prevents
                # ORT from replacing DQ + MatMul with a lossy MatMulNBits.
                packed = ExportWeight.apply(self.packed, torch.ones_like(self.scale)).round()
                q = (inputs.float() / self.step).round().clamp(-128, 127)
                output = F.linear(q, packed).double() * (self.scale * self.step).double()
                return (output if self.bias is None else output + self.bias.double()).float()
            elif self.packed is not None:
                weight = ExportWeight.apply(self.packed, self.scale)
            elif (self.hardware and inputs.is_cuda and not torch.is_grad_enabled()
                  and rows >= 32 and rows % 8 == 0):
                self.refresh_int8()
                activations = (inputs / self.step).round().clamp(-128, 127).to(torch.int8)
                matrix = activations.reshape(-1, self.in_features)
                product = torch._int_mm(matrix, self.cached_weight.t())
                result = product[:, :self.out_features].float() * (self.cached_scale * self.step)
                result=result.view(*inputs.shape[:-1], self.out_features)
                return result if self.bias is None else result + self.bias
            else:
                scale = weight.detach().abs().amax(1, keepdim=True).clamp_min(1e-7) / 127
                # PPO must score the same distribution that generated the action.
                # Preserve the hardware INT8 forward path while differentiating
                # through the BF16 fake-quantized matmul below.
                if (self.match_rollout and self.hardware and inputs.is_cuda
                        and torch.is_grad_enabled() and rows >= 32 and rows % 8 == 0):
                    with torch.no_grad():
                        q = (inputs.float()/self.step).round().clamp(-128,127).to(torch.int8)
                        w = (weight/scale).round().clamp(-127,127).to(torch.int8)
                        if self.pad_out:
                            w = F.pad(w, (0, 0, 0, self.pad_out))
                        product = torch._int_mm(q.reshape(-1,self.in_features),w.t())[:, :self.out_features]
                        replay_value = product.float() * (scale.flatten()*self.step)
                        replay_value = replay_value.view(*inputs.shape[:-1],self.out_features)
                        if self.bias is not None:
                            replay_value = replay_value + self.bias
                rounded = (weight.detach() / scale).round().clamp(-127, 127) * scale
                # Straight-through estimator: forward uses rounded weights, backward updates FP32 parameters.
                weight = weight + (rounded - weight.detach())
            inputs = torch.fake_quantize_per_tensor_affine(inputs.float(), self.step, 0, -128, 127)
        if self.fast_replay and replay_value is not None and self.bias is None and self.mixed:
            return _ReplayLinear.apply(inputs, weight, replay_value)
        if self.mixed and inputs.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                output = F.linear(inputs, weight, self.bias).float()
        else:
            output = F.linear(inputs, weight, self.bias)
        if replay_value is not None:
            return replay_value + (output - output.detach())
        return output


def configure_precision(model, precision="fp32", quantization="none", inference_backend="torch", export=False, precise_export=False):
    for name, layer in model.named_modules():
        if name.startswith('velocity_head.'):
            continue
        if export and precise_export and quantization == "int8" and isinstance(layer, nn.LayerNorm):
            layer.__class__ = ExportNorm
        if not isinstance(layer, nn.Linear):
            continue
        # Preserve parameter identities because PPO already owns the optimizer.
        layer.__class__ = PolicyLinear
        layer.match_rollout = hasattr(model,"scales") and hasattr(model,"passes")
        layer.mixed = precision == "bf16"
        layer.quantized = quantization == "int8"
        layer.fast_replay = (layer.match_rollout and not export and
                             getattr(model.local, "fused", False))
        # QKV has 24 outputs. Pad only the packed matrix, never the parameters.
        layer.pad_out = 8 if layer.fast_replay and (layer.in_features, layer.out_features) == (16, 24) else 0
        layer.hardware = (inference_backend == "int8" and layer.in_features % 16 == 0
                          and (layer.out_features + layer.pad_out) % 16 == 0)
        layer.step = (32. if name == "embedding.0" and not layer.match_rollout else 6.) / 127
        layer.precise_export = precise_export
        layer.packed = None
        layer.cached_version = None
        if export and layer.quantized:
            weight = layer.weight.detach()
            layer.scale = weight.abs().amax(1).clamp_min(1e-7) / 127
            layer.packed = (weight / layer.scale[:, None]).round().clamp(-127, 127).to(torch.int8)
