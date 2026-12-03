import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel

from scalarmix import ScalarMix


class Bert_Embedding(nn.Module):
    def __init__(self, bert_path, bert_layer, bert_dim=None, freeze=True):
        super(Bert_Embedding, self).__init__()
        self.bert = AutoModel.from_pretrained(bert_path)
        total_layers = getattr(self.bert.config, 'num_hidden_layers', 12) + 1
        self.bert_layer = max(1, min(int(bert_layer), total_layers))
        self.hidden_size = getattr(self.bert.config, 'hidden_size', bert_dim or 768)
        self.scalar_mix = ScalarMix(self.hidden_size, self.bert_layer)

        if freeze:
            self.freeze()

    def forward(self, subword_idxs, subword_masks, token_starts_masks, sens=None):
        sen_lens = token_starts_masks.sum(dim=1)
        outs = self.bert(
            input_ids=subword_idxs,
            attention_mask=subword_masks,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_outs = outs.hidden_states[-self.bert_layer:]
        bert_outs = self.scalar_mix(hidden_outs)
        bert_outs = torch.split(bert_outs[token_starts_masks], sen_lens.tolist())
        return pad_sequence(bert_outs, batch_first=True)

    def freeze(self):
        for para in self.bert.parameters():
            para.requires_grad = False


class Bert_Encoder(Bert_Embedding):
    def __init__(self, bert_path, bert_dim, freeze=False):
        super(Bert_Encoder, self).__init__(bert_path, bert_layer=1, bert_dim=bert_dim, freeze=freeze)
