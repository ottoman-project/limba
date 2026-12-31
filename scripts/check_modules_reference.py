"""Print the independent PyTorch values used in examples/research/src/checks.yugo."""
import torch


def references():
    for kind in (torch.nn.RNNCell, torch.nn.GRUCell, torch.nn.LSTMCell):
        layer = kind(2, 2).double()
        with torch.no_grad():
            for i, param in enumerate((layer.weight_ih, layer.bias_ih, layer.weight_hh, layer.bias_hh)):
                data = (torch.arange(param.numel(), dtype=torch.double) % 7 - 3 + i) / 10
                param.copy_(data.view(2, -1).T if param.dim() == 2 else data)
        x = torch.tensor([[.3, -.7]], dtype=torch.double, requires_grad=True)
        h = torch.tensor([[.1, -.2]], dtype=torch.double)
        result = layer(x, (h, h) if kind == torch.nn.LSTMCell else h)
        y = result[0] if isinstance(result, tuple) else result
        y.sum().backward()
        print(kind.__name__, "output", y.detach().tolist(), "dx", x.grad.tolist())

    q = torch.tensor([[[.2, -.6], [.3, .5]]], dtype=torch.double, requires_grad=True)
    memory = torch.tensor([[[1., 2.], [3., 4.], [5., 6.]]], dtype=torch.double, requires_grad=True)
    keys, values = memory[..., :1], memory[..., 1:]
    mask = torch.tensor([[True, True, False]])
    output = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).unsqueeze(-1), keys.unsqueeze(1), values.unsqueeze(1), attn_mask=mask)
    output = output.squeeze(-1).transpose(1, 2)
    output.sum().backward()
    print("cross output", output.detach().tolist(), "dq", q.grad.tolist(), "dm", memory.grad.tolist())


if __name__ == "__main__":
    references()
