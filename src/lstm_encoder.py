from types import SimpleNamespace

import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoConfig

import config as C


class LSTMEncoder(nn.Module):
    def __init__(self, d_emb=300, d_hid=256, layers=2, dropout=0.33, pad_id=1,
                 vocab_size=None):
        super().__init__()
        V = vocab_size or AutoConfig.from_pretrained(C.BERT_MODEL).vocab_size
        self.emb = nn.Embedding(V, d_emb, padding_idx=pad_id)
        self.lstm = nn.LSTM(d_emb, d_hid, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.config = SimpleNamespace(hidden_size=2 * d_hid)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        x = self.drop(self.emb(input_ids))
        L = input_ids.size(1)
        lens = (attention_mask.sum(1) if attention_mask is not None
                else input_ids.new_full((input_ids.size(0),), L)).clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=L)
        return SimpleNamespace(last_hidden_state=out)
