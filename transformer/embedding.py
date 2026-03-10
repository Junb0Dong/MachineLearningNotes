from torch import nn
from transformers import AutoConfig
from transformers import AutoTokenizer

model_ckpt = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt)

text = "time flies like an arrow"
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
print(inputs.input_ids)

config = AutoConfig.from_pretrained(model_ckpt)
token_emb = nn.Embedding(config.vocab_size, config.hidden_size)
print(token_emb)

inputs_embeds = token_emb(inputs.input_ids)
print(inputs_embeds.size())

import torch
from math import sqrt
Q = K = V = inputs_embeds
print("Q.size(): ", Q.size())
dim_k = Q.size(-1)
print("dim_k: ", dim_k)
scores = torch.matmul(Q, K.transpose(-2, -1)) / sqrt(dim_k)
print("scores.size(): ", scores.size())
print(scores)