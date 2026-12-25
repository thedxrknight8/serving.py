import json
import dataclasses 
import torch   

DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}

@dataclasses.dataclass(frozen=True)
class ModelConfig:
    eos_token_id: int 
    num_attention_heads: int
    num_hidden_layers: int
    head_dim: int
    hidden_size: int
    intermediate_size: int
    max_position_embeddings: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: int
    tie_word_embeddings: bool
    vocab_size: int
    dtype: str
    device: str

    @classmethod
    def load_config_from_path(cls, file_path: str, device: str = "cpu") -> "ModelConfig":
        with open(file_path, "r") as file:
            model_config_from_path: dict = json.load(file)

        return cls(
            eos_token_id=model_config_from_path["eos_token_id"],
            num_attention_heads=model_config_from_path["num_attention_heads"],
            num_hidden_layers=model_config_from_path["num_hidden_layers"],
            head_dim=model_config_from_path["head_dim"],
            hidden_size=model_config_from_path["hidden_size"],
            intermediate_size=model_config_from_path["intermediate_size"],
            max_position_embeddings=model_config_from_path["max_position_embeddings"],
            num_key_value_heads=model_config_from_path["num_key_value_heads"],
            rms_norm_eps=model_config_from_path["rms_norm_eps"],
            rope_theta=model_config_from_path["rope_theta"],
            tie_word_embeddings=model_config_from_path["tie_word_embeddings"],
            vocab_size=model_config_from_path["vocab_size"],
            dtype=DTYPE_MAP[model_config_from_path["torch_dtype"]],
            device=device
        )
