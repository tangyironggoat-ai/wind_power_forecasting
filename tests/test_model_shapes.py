import torch

from src.models.gru import GRUForecaster
from src.models.lstm import LSTMForecaster
from src.models.tcn import TCNForecaster
from src.models.tcn_gru_attention import TCNGRUAttentionForecaster


def test_model_output_shapes_for_required_prediction_lengths():
    x = torch.randn(5, 96, 9)
    model_classes = [LSTMForecaster, GRUForecaster, TCNForecaster, TCNGRUAttentionForecaster]
    for pred_len in [1, 4, 16]:
        for cls in model_classes:
            model = cls(input_dim=9, pred_len=pred_len)
            y = model(x)
            assert tuple(y.shape) == (5, pred_len)
