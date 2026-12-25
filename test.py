import torch
import torch.nn as nn

from transformers import AutoTokenizer, AutoModelForCausalLM
from model.qwen import Qwen
from model.model_config import ModelConfig
from model.weight_loader import Loader

MODEL_NAME = "Qwen/Qwen3-0.6B"
CONFIG_PATH = "config/config.json"
LOADER_PATH = "config/model.safetensors"

cfg = ModelConfig.load_config_from_path(CONFIG_PATH)
loader = Loader(LOADER_PATH)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
ref = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(dtype=torch.float32)

prompts = [
    "Hello. How are you!",
    "What is the capital of Paris?",
    "Give me a short introduction to what LLMs are",
    "What is a tokenizer?"
]

model = Qwen(loader, cfg).to(dtype=torch.float32)
encoded = torch.Tensor(tokenizer(prompts, padding_side="right", padding=True)['input_ids'], device="cpu").int()

model.eval()
with torch.inference_mode():
    actual = model(encoded)
    expected = ref(encoded).logits
    print(actual.shape)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
    print("Passed torch.testing for closeness (FP32) for logits.")
