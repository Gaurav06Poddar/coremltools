import torch

import coremltools as ct
from coremltools.converters.mil.frontend.torch.ops import _TORCH_OPS_REGISTRY


class _WhereScalarModel(torch.nn.Module):
    def forward(self, x):
        return torch.where(x > 0.5, 0.0, 1.0)


def test_where_scalarself_registered_and_promotes_scalar_dtypes():
    assert _TORCH_OPS_REGISTRY["where.scalarself"] is _TORCH_OPS_REGISTRY["where"]

    x = torch.randn(1, 3, 4, 4)
    ep = torch.export.export(_WhereScalarModel().eval(), (x,)).run_decompositions({})
    mil_prog = ct.convert(
        ep,
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32,
        convert_to="milinternal",
    )
    main_block = mil_prog.functions["main"]
    select_ops = [op for op in main_block.operations if op.op_type == "select"]
    assert len(select_ops) == 1
    assert select_ops[0].outputs[0].shape == (1, 3, 4, 4)
