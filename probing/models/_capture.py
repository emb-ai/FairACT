"""Helpers for capturing last-token hidden states with forward wrappers and hooks."""

import types

import torch


def last_token(output) -> torch.Tensor:
    """``[batch, tokens, hidden]`` block output -> owned CPU copy of ``[batch, hidden]``."""
    value = output[0] if isinstance(output, (tuple, list)) else output
    if value.dim() == 2:
        value = value.unsqueeze(0)
    return value.detach()[:, -1, :].to("cpu").clone(memory_format=torch.contiguous_format)


class LanguageModelCapture:
    """Wrap a decoder's ``forward`` to record every layer's last token on each call.

    The first call of an inference is the prompt prefill; every later call decodes one
    token with the KV cache. The embedding output (``hidden_states[0]``) is dropped.
    """

    def __init__(self, module):
        self.module = module
        self.original = module.forward
        self.calls = []
        unbound = module.forward.__func__
        capture = self

        def forward(this, *args, **kwargs):
            kwargs["output_hidden_states"] = True
            kwargs["return_dict"] = True
            out = unbound(this, *args, **kwargs)
            states = out.hidden_states
            seq_len = int(states[-1].shape[1])
            if capture.calls and seq_len != 1:
                raise RuntimeError(f"expected one-token decode step, got {seq_len} tokens")
            capture.calls.append(torch.stack([last_token(h)[0] for h in states[1:]]))
            return out

        module.forward = types.MethodType(forward, module)

    def reset(self):
        self.calls = []

    def pack(self):
        """Return ``prefill [layer, hidden]`` and ``decode [step, layer, hidden]``."""
        if len(self.calls) < 2:
            raise RuntimeError("expected one prefill and at least one decode call")
        return self.calls[0], torch.stack(self.calls[1:])

    def remove(self):
        self.module.forward = self.original


class BlockHooks:
    """Forward hooks on lists of blocks; records one last-token vector per call."""

    def __init__(self, groups: dict):
        self.groups = groups
        self.values = {}
        self.handles = []
        for name, blocks in groups.items():
            for index, block in enumerate(blocks):
                self.handles.append(block.register_forward_hook(self._hook(name, index)))
        self.reset()

    def _hook(self, name, index):
        def hook(_module, _inputs, output):
            self.values[name][index].append(last_token(output))
        return hook

    def reset(self):
        self.values = {name: [[] for _ in blocks] for name, blocks in self.groups.items()}

    def stacked(self, name: str, calls: int) -> torch.Tensor:
        """``[calls, blocks, batch, hidden]`` for one group, checking the call count."""
        layers = self.values[name]
        if any(len(v) != calls for v in layers):
            raise RuntimeError(f"{name}: expected {calls} calls per block, got {[len(v) for v in layers]}")
        return torch.stack([torch.stack([v[c] for v in layers]) for c in range(calls)])

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
