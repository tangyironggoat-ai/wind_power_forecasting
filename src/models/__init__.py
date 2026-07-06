from src.models.gru import GRUForecaster
from src.models.lstm import LSTMForecaster
from src.models.persistence import persistence_predict
from src.models.tcn import TCNForecaster
from src.models.tcn_gru_attention import TCNGRUAttentionForecaster


def build_model(model_name: str, input_dim: int, pred_len: int, params: dict):
    name = model_name.lower()
    if name == "lstm":
        return LSTMForecaster(input_dim=input_dim, pred_len=pred_len, **params.get("lstm", {}))
    if name == "gru":
        return GRUForecaster(input_dim=input_dim, pred_len=pred_len, **params.get("gru", {}))
    if name == "tcn":
        return TCNForecaster(input_dim=input_dim, pred_len=pred_len, **params.get("tcn", {}))
    if name == "tcn_gru_attention":
        return TCNGRUAttentionForecaster(
            input_dim=input_dim,
            pred_len=pred_len,
            **params.get("tcn_gru_attention", {}),
        )
    raise ValueError(f"Unsupported model_name={model_name}")
