import torch
import torch.nn as nn

from norms import RMSNorm
from weight_loader import Loader
from model_config import ModelConfig
from transformers import AutoTokenizer, PreTrainedTokenizerFast

class Qwen:
    cfg: ModelConfig
    loader: Loader

    embd_tok: nn.Embedding
    tokenizer: PreTrainedTokenizerFast

    def __init__(self, cfg: ModelConfig, loader: Loader):
        super().__init__()
        self.cfg = cfg
        self.loader = loader

        self.embd_tok = nn.Embedding(self.cfg["vocab_size"], self.cfg["hidden_size"], device=self.cfg["device"])
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

        