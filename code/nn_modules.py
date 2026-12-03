import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.autograd import Variable
# import numpy as np
# from torch.nn import functional, init
from common import *
from flip_gradient import *

from bertembed import *
from bertvocab import *
from CacheManager import cacheManager





# import torch
# import torch.nn.functional as F

# def topp_csls_similarity_fusion(self, zh, en, tar, lam, top_p=0.9, k_csls=10, temperature=1.0,
#                                 batch_indices=None, zh_cs=None, en_cs=None, fun=None):
#     if zh_cs is None or en_cs is None:
#         print("Error: zh_cs and en_cs must be provided and cannot be None.")
#         exit(1)

#     if batch_indices is None:
#         print("Error: batch_indices must be provided and cannot be None.")
#         exit(1)

#     lam_clamped = 0.1 + 0.8 * torch.sigmoid(lam)

#     # ==========================================
#     # 步骤 1：尝试从 Cache 中按 batch_indices 读取历史特征
#     # ==========================================
#     all_cached = True
#     cached_zh, cached_en = [], []

#     for idx in batch_indices:
#         z_c = zh_cs.get_value(index=idx)
#         e_c = en_cs.get_value(index=idx)

#         # 只要有一个样本的特征没在缓存里，就认定缓存未命中
#         if z_c is None or e_c is None:
#             all_cached = False
#             break
#         cached_zh.append(z_c)
#         cached_en.append(e_c)

#     # ==========================================
#     # 步骤 2：分支处理 (命中 vs 未命中)
#     # ==========================================
#     if all_cached and len(cached_zh) > 0:
#         # [命中缓存]：直接堆叠成 Tensor，并对齐到 tar 所在设备
#         zh_weighted = torch.stack(cached_zh).to(tar.device)
#         en_weighted = torch.stack(cached_en).to(tar.device)

#     else:
#         # [未命中缓存]：执行完整的 CSLS + Top-P 计算
#         tar_n = F.normalize(tar, p=2, dim=-1)
#         zh_n = F.normalize(zh, p=2, dim=-1)
#         en_n = F.normalize(en, p=2, dim=-1)

#         sim_zh = torch.bmm(tar_n, zh_n.transpose(1, 2))
#         sim_en = torch.bmm(tar_n, en_n.transpose(1, 2))

#         def apply_csls(sim, k_neighbors):
#             r_src = torch.topk(sim, k=min(k_neighbors, sim.size(1)), dim=1).values.mean(dim=1, keepdim=True)
#             r_tar = torch.topk(sim, k=min(k_neighbors, sim.size(2)), dim=2).values.mean(dim=2, keepdim=True)
#             return 2 * sim - r_tar - r_src

#         zh_csls = apply_csls(sim_zh, k_csls)
#         en_csls = apply_csls(sim_en, k_csls)

#         def filter_top_p(logits, p):
#             sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
#             cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

#             mask = cumulative_probs > p
#             mask[..., 1:] = mask[..., :-1].clone()
#             mask[..., 0] = False

#             indices_to_remove = torch.empty_like(mask).scatter_(-1, sorted_indices, mask)
#             return logits.masked_fill(indices_to_remove, -1e9)

#         zh_filtered = filter_top_p(zh_csls / temperature, top_p)
#         en_filtered = filter_top_p(en_csls / temperature, top_p)

#         zh_weights = F.softmax(zh_filtered, dim=-1)
#         en_weights = F.softmax(en_filtered, dim=-1)

#         zh_weighted = torch.bmm(zh_weights, zh)
#         en_weighted = torch.bmm(en_weights, en)

#         # ==========================================
#         # 步骤 3：按 batch_indices 写回 Cache
#         # ==========================================
#         for i, idx in enumerate(batch_indices):
#             zh_cs.update_value(index=idx, new_value=zh_weighted[i].detach().clone())
#             en_cs.update_value(index=idx, new_value=en_weighted[i].detach().clone())

#     # ==========================================
#     # 步骤 4：最终残差融合
#     # ==========================================
#     fused_context = lam_clamped * zh_weighted + (1 - lam_clamped) * en_weighted
#     return tar + fused_context


# class EnglishAuxiliaryFusion(nn.Module):
#     def __init__(self, hidden_size):
#         super(EnglishAuxiliaryFusion, self).__init__()
#         self.gate = nn.Linear(hidden_size * 2, hidden_size)
#         weights = orthonormal_initializer(hidden_size, hidden_size * 2)
#         self.gate.weight.data = torch.from_numpy(weights)
#         self.gate.bias.data.zero_()

#     def forward(self, primary_states, auxiliary_states):
#         gate = torch.sigmoid(self.gate(torch.cat((primary_states, auxiliary_states), dim=-1)))
#         return gate * primary_states + (1.0 - gate) * auxiliary_states


# class InputLayer(nn.Module):
#     def __init__(self, name, conf, word_dict_size, ext_word_dict_size, char_dict_size, tag_dict_size,
#                  ext_word_embeddings_np, bert_path, bert_dim, bert_layer, lam_param, is_fine_tune=True):
#         super(InputLayer, self).__init__()
#         self._name = name
#         self._conf = conf
#         self.lam_param = lam_param
#         self._primary_encoder = Bert_Embedding(
#             bert_path,
#             bert_layer,
#             bert_dim,
#             freeze=not conf.encoder_finetune,
#         )
#         self._encoder_output_dim = conf.encoder_output_dim if conf.encoder_output_dim > 0 else self._primary_encoder.hidden_size
#         self._primary_projection = self._build_projection(self._primary_encoder.hidden_size, self._encoder_output_dim)
#         self._char_output_dim = 0
#         self._char_encoder = None
#         if conf.is_charlstm:
#             self._char_encoder = CharLSTM(int(char_dict_size), 200, int(conf.tag_emb_dim / 2), True)
#             self._char_output_dim = conf.tag_emb_dim
#         self.output_dim = self._encoder_output_dim + self._char_output_dim
#         self._output_norm = nn.LayerNorm(self.output_dim)
#         self._dropout = nn.Dropout(conf.emb_dropout_ratio)

#         self._use_en_aux_encoder = conf.use_en_aux_encoder and len(conf.en_aux_model_path.strip()) > 0
#         self._en_aux_domain_id = conf.en_aux_domain_id
#         if self._use_en_aux_encoder:
#             self._en_aux_encoder = Bert_Embedding(
#                 conf.en_aux_model_path,
#                 conf.en_aux_layer_num,
#                 conf.en_aux_hidden_size,
#                 freeze=not conf.en_aux_finetune,
#             )
#             self._en_aux_projection = self._build_projection(self._en_aux_encoder.hidden_size, self._encoder_output_dim)
#             self._en_aux_fusion = EnglishAuxiliaryFusion(self._encoder_output_dim)
#         else:
#             self._en_aux_encoder = None
#             self._en_aux_projection = None
#             self._en_aux_fusion = None
#         self.zh_final = None
#         self.en_final = None

#     def _build_projection(self, input_size, output_size):
#         if input_size == output_size:
#             return nn.Identity()

#         linear = nn.Linear(input_size, output_size)
#         weights = orthonormal_initializer(output_size, input_size)
#         linear.weight.data = torch.from_numpy(weights)
#         linear.bias.data.zero_()
#         return linear

#     @property
#     def name(self):
#         return self._name

#     def forward(self, words, ext_words, tags, domains, domain_id, word_lens_encoder, char_idxs_encoder, subword_idxs,
#                 subword_masks, token_starts_masks, sens, cuda_device, batch_indices=None, is_align_train=False,
#                 z_c=None, e_c=None):
#         primary_states = self._primary_encoder(subword_idxs, subword_masks, token_starts_masks, sens)
#         primary_states = self._primary_projection(primary_states)

#         if self._use_en_aux_encoder and domain_id == self._en_aux_domain_id:
#             aux_states = self._en_aux_encoder(subword_idxs, subword_masks, token_starts_masks, sens)
#             aux_states = self._en_aux_projection(aux_states)
#             primary_states, aux_states = self.match_tensor_shape(primary_states, aux_states)
#             encoder_states = self._en_aux_fusion(primary_states, aux_states)
#         else:
#             encoder_states = primary_states

#         encoder_states = self._align_sequence_length(encoder_states, words.size(1))

#         if self._char_encoder is not None:
#             char_states = self._char_encoder(char_idxs_encoder, word_lens_encoder)
#             char_states = char_states.view(words.size(0), words.size(1), -1)
#             encoder_states = torch.cat((encoder_states, char_states.to(encoder_states.device)), dim=-1)

#         if self.training and is_align_train:
#             if domain_id == 1:
#                 self.zh_final = encoder_states.detach()
#             elif domain_id == 2:
#                 self.en_final = encoder_states.detach()
#             elif self.zh_final is not None and self.en_final is not None:
#                 zh_states = self._align_states_for_fusion(self.zh_final, encoder_states)
#                 en_states = self._align_states_for_fusion(self.en_final, encoder_states)
#                 encoder_states = topp_csls_similarity_fusion(
#                     self,
#                     zh_states,
#                     en_states,
#                     encoder_states,
#                     self.lam_param,
#                     top_p=0.9,
#                     k_csls=10,
#                     temperature=1.0,
#                     batch_indices=batch_indices,
#                     zh_cs=z_c,
#                     en_cs=e_c,
#                 )
#                 self.zh_final = None
#                 self.en_final = None

#         encoder_states = self._output_norm(encoder_states)
#         if self.training:
#             encoder_states = self._dropout(encoder_states)

#         balance_loss = encoder_states.new_tensor(0.0)
#         return encoder_states, encoder_states, balance_loss

#     def match_tensor_shape(self, source, target):
#         bsz_tgt, len_tgt, dim_tgt = target.shape
#         bsz_src, len_src, dim_src = source.shape

#         assert dim_src == dim_tgt, f"Embedding dim mismatch: {dim_src} != {dim_tgt}"

#         if bsz_src < bsz_tgt:
#             pad = torch.zeros(bsz_tgt - bsz_src, len_src, dim_src, device=source.device)
#             source = torch.cat([source, pad], dim=0)
#         elif bsz_src > bsz_tgt:
#             source = source[:bsz_tgt]

#         if len_src < len_tgt:
#             pad = torch.zeros(source.size(0), len_tgt - len_src, dim_src, device=source.device)
#             source = torch.cat([source, pad], dim=1)
#         elif len_src > len_tgt:
#             source = source[:, :len_tgt, :]

#         return source, target

#     def _align_sequence_length(self, states, target_len):
#         cur_len = states.size(1)
#         if cur_len < target_len:
#             pad = torch.zeros(states.size(0), target_len - cur_len, states.size(2), device=states.device)
#             states = torch.cat((states, pad), dim=1)
#         elif cur_len > target_len:
#             states = states[:, :target_len, :]
#         return states

#     def _align_states_for_fusion(self, source_states, target_states):
#         source_states = source_states.to(target_states.device)
#         bsz_src, len_src, dim_src = source_states.shape
#         bsz_tgt, len_tgt, dim_tgt = target_states.shape

#         assert dim_src == dim_tgt, f"Fusion dim mismatch: {dim_src} != {dim_tgt}"

#         if bsz_src < bsz_tgt:
#             pad = torch.zeros(bsz_tgt - bsz_src, len_src, dim_src, device=target_states.device)
#             source_states = torch.cat((source_states, pad), dim=0)
#         elif bsz_src > bsz_tgt:
#             source_states = source_states[:bsz_tgt]

#         if len_src < len_tgt:
#             pad = torch.zeros(source_states.size(0), len_tgt - len_src, dim_src, device=target_states.device)
#             source_states = torch.cat((source_states, pad), dim=1)
#         elif len_src > len_tgt:
#             source_states = source_states[:, :len_tgt, :]

#         return source_states



class CharLSTM(torch.nn.Module):
    def __init__(self, n_char, char_dim, char_hidden, bidirectional=True):
        super(CharLSTM, self).__init__()
        self.char_embedding = torch.nn.Embedding(n_char, char_dim, padding_idx=0)
        self.bidirectional = bidirectional
        self.char_lstm = torch.nn.LSTM(input_size=char_dim, hidden_size=char_hidden, num_layers=1, \
                                       bidirectional=bidirectional, bias=True, batch_first=True)

    def forward(self, chars, chars_lengths):
        # chars_lengths= torch.from_numpy(chars_lengths)
        sorted_lengths, sorted_index = torch.sort(chars_lengths, dim=0, descending=True)
        maxlen = sorted_lengths[0]
        sorted_chars = chars[sorted_index, :maxlen]
        # sorted_chars = Variable(torch.from_numpy(sorted_chars),requires_grad=False)
        sorted_chars = Variable(sorted_chars, requires_grad=False)
        # emb = self.char_embedding(sorted_chars.cuda())
        emb = self.char_embedding(sorted_chars)
        input = nn.utils.rnn.pack_padded_sequence(emb, sorted_lengths.cpu().numpy(), batch_first=True)
        raw_index = torch.sort(sorted_index, dim=0)[1]
        raw_index = Variable(raw_index, requires_grad=False)
        out, h = self.char_lstm(input, None)
        if not self.bidirectional:
            hidden_state = h[0]
        else:
            hidden_state = torch.unsqueeze(torch.cat((h[0][0], h[0][1]), 1), 0)
        # return torch.index_select(hidden_state.cuda(), 1, raw_index.cuda())
        return torch.index_select(hidden_state, 1, raw_index)

import torch
import torch.nn.functional as F


class PriorGuidedDynamicFusion(nn.Module):
    def __init__(self, hidden_size):
        super(PriorGuidedDynamicFusion, self).__init__()
        self.score_proj = nn.Linear(hidden_size * 2, hidden_size)
        score_weights = orthonormal_initializer(hidden_size, hidden_size * 2)
        self.score_proj.weight.data = torch.from_numpy(score_weights)
        self.score_proj.bias.data.zero_()

        self.gate_proj = nn.Linear(hidden_size * 3, hidden_size)
        gate_weights = orthonormal_initializer(hidden_size, hidden_size * 3)
        self.gate_proj.weight.data = torch.from_numpy(gate_weights)
        self.gate_proj.bias.data.zero_()

        self.update_proj = nn.Linear(hidden_size * 2, hidden_size)
        update_weights = orthonormal_initializer(hidden_size, hidden_size * 2)
        self.update_proj.weight.data = torch.from_numpy(update_weights)
        self.update_proj.bias.data.zero_()

    def forward(self, zh, en, tar, lam, batch_indices=None, zh_cs=None, en_cs=None):
        if zh_cs is None or en_cs is None or batch_indices is None:
            return tar

        cached_zh, cached_en = self._read_cache(batch_indices, zh_cs, en_cs, tar.device)
        if cached_zh is None or cached_en is None:
            zh_context = self._build_context(tar, zh)
            en_context = self._build_context(tar, en)
            self._write_cache(batch_indices, zh_context, en_context, zh_cs, en_cs)
        else:
            zh_context, en_context = cached_zh, cached_en

        gate_input = torch.cat((tar, zh_context, en_context), dim=-1)
        gate_logits = self.gate_proj(gate_input)

        lam_prior = torch.sigmoid(lam)
        lam_prior = 0.1 + 0.8 * lam_prior
        lam_prior = lam_prior.view(1, 1, 1)

        gate = torch.sigmoid(gate_logits)
        gate = lam_prior * gate + (1.0 - lam_prior) * (1.0 - gate)

        mixed_context = gate * zh_context + (1.0 - gate) * en_context
        update_gate = torch.sigmoid(self.update_proj(torch.cat((tar, mixed_context), dim=-1)))
        return tar + update_gate * mixed_context

    def _build_context(self, tar, source):
        tar_norm = F.normalize(tar, p=2, dim=-1)
        source_norm = F.normalize(source, p=2, dim=-1)
        pair_features = torch.cat((tar_norm.unsqueeze(2).expand(-1, -1, source.size(1), -1),
                                   source_norm.unsqueeze(1).expand(-1, tar.size(1), -1, -1)), dim=-1)
        scores = self.score_proj(pair_features).sum(dim=-1)
        attn = F.softmax(scores, dim=-1)
        return torch.bmm(attn, source)

    def _read_cache(self, batch_indices, zh_cs, en_cs, device):
        cached_zh, cached_en = [], []
        for idx in batch_indices:
            zh_item = zh_cs.get_value(index=idx)
            en_item = en_cs.get_value(index=idx)
            if zh_item is None or en_item is None:
                return None, None
            cached_zh.append(zh_item)
            cached_en.append(en_item)
        return torch.stack(cached_zh).to(device), torch.stack(cached_en).to(device)

    def _write_cache(self, batch_indices, zh_context, en_context, zh_cs, en_cs):
        for i, idx in enumerate(batch_indices):
            zh_cs.update_value(index=idx, new_value=zh_context[i].detach().clone())
            en_cs.update_value(index=idx, new_value=en_context[i].detach().clone())


class EnglishAuxiliaryFusion(nn.Module):
    def __init__(self, hidden_size):
        super(EnglishAuxiliaryFusion, self).__init__()
        self.gate = nn.Linear(hidden_size * 2, hidden_size)
        weights = orthonormal_initializer(hidden_size, hidden_size * 2)
        self.gate.weight.data = torch.from_numpy(weights)
        self.gate.bias.data.zero_()

    def forward(self, primary_states, auxiliary_states):
        gate = torch.sigmoid(self.gate(torch.cat((primary_states, auxiliary_states), dim=-1)))
        return gate * primary_states + (1.0 - gate) * auxiliary_states


class InputLayer(nn.Module):
    def __init__(self, name, conf, word_dict_size, ext_word_dict_size, char_dict_size, tag_dict_size,
                 ext_word_embeddings_np, bert_path, bert_dim, bert_layer, lam_param, is_fine_tune=True):
        super(InputLayer, self).__init__()
        self._name = name
        self._conf = conf
        self.lam_param = lam_param
        self._primary_encoder = Bert_Embedding(
            bert_path,
            bert_layer,
            bert_dim,
            freeze=not conf.encoder_finetune,
        )
        self._encoder_output_dim = conf.encoder_output_dim if conf.encoder_output_dim > 0 else self._primary_encoder.hidden_size
        self._primary_projection = self._build_projection(self._primary_encoder.hidden_size, self._encoder_output_dim)
        self._char_output_dim = 0
        self._char_encoder = None
        if conf.is_charlstm:
            self._char_encoder = CharLSTM(int(char_dict_size), 200, int(conf.tag_emb_dim / 2), True)
            self._char_output_dim = conf.tag_emb_dim
        self.output_dim = self._encoder_output_dim + self._char_output_dim
        self._output_norm = nn.LayerNorm(self.output_dim)
        self._dropout = nn.Dropout(conf.emb_dropout_ratio)

        self._use_en_aux_encoder = conf.use_en_aux_encoder and len(conf.en_aux_model_path.strip()) > 0
        self._en_aux_domain_id = conf.en_aux_domain_id
        if self._use_en_aux_encoder:
            self._en_aux_encoder = Bert_Embedding(
                conf.en_aux_model_path,
                conf.en_aux_layer_num,
                conf.en_aux_hidden_size,
                freeze=not conf.en_aux_finetune,
            )
            self._en_aux_projection = self._build_projection(self._en_aux_encoder.hidden_size, self._encoder_output_dim)
            self._en_aux_fusion = EnglishAuxiliaryFusion(self._encoder_output_dim)
        else:
            self._en_aux_encoder = None
            self._en_aux_projection = None
            self._en_aux_fusion = None
        self._align_fusion = PriorGuidedDynamicFusion(self.output_dim)
        self.zh_final = None
        self.en_final = None

    def _build_projection(self, input_size, output_size):
        if input_size == output_size:
            return nn.Identity()

        linear = nn.Linear(input_size, output_size)
        weights = orthonormal_initializer(output_size, input_size)
        linear.weight.data = torch.from_numpy(weights)
        linear.bias.data.zero_()
        return linear

    @property
    def name(self):
        return self._name

    def forward(self, words, ext_words, tags, domains, domain_id, word_lens_encoder, char_idxs_encoder, subword_idxs,
                subword_masks, token_starts_masks, sens, cuda_device, batch_indices=None, is_align_train=False,
                z_c=None, e_c=None):
        primary_states = self._primary_encoder(subword_idxs, subword_masks, token_starts_masks, sens)
        primary_states = self._primary_projection(primary_states)

        if self._use_en_aux_encoder and domain_id == self._en_aux_domain_id:
            aux_states = self._en_aux_encoder(subword_idxs, subword_masks, token_starts_masks, sens)
            aux_states = self._en_aux_projection(aux_states)
            primary_states, aux_states = self.match_tensor_shape(primary_states, aux_states)
            encoder_states = self._en_aux_fusion(primary_states, aux_states)
        else:
            encoder_states = primary_states

        encoder_states = self._align_sequence_length(encoder_states, words.size(1))

        if self._char_encoder is not None:
            char_states = self._char_encoder(char_idxs_encoder, word_lens_encoder)
            char_states = char_states.view(words.size(0), words.size(1), -1)
            encoder_states = torch.cat((encoder_states, char_states.to(encoder_states.device)), dim=-1)

        if self.training and is_align_train:
            if domain_id == 1:
                self.zh_final = encoder_states.detach()
            elif domain_id == 2:
                self.en_final = encoder_states.detach()
            elif self.zh_final is not None and self.en_final is not None:
                zh_states = self._align_states_for_fusion(self.zh_final, encoder_states)
                en_states = self._align_states_for_fusion(self.en_final, encoder_states)
                encoder_states = self._align_fusion(
                    zh_states,
                    en_states,
                    encoder_states,
                    self.lam_param,
                    batch_indices=batch_indices,
                    zh_cs=z_c,
                    en_cs=e_c,
                )
                self.zh_final = None
                self.en_final = None

        encoder_states = self._output_norm(encoder_states)
        if self.training:
            encoder_states = self._dropout(encoder_states)

        balance_loss = encoder_states.new_tensor(0.0)
        return encoder_states, encoder_states, balance_loss

    def match_tensor_shape(self, source, target):
        bsz_tgt, len_tgt, dim_tgt = target.shape
        bsz_src, len_src, dim_src = source.shape

        assert dim_src == dim_tgt, f"Embedding dim mismatch: {dim_src} != {dim_tgt}"

        if bsz_src < bsz_tgt:
            pad = torch.zeros(bsz_tgt - bsz_src, len_src, dim_src, device=source.device)
            source = torch.cat([source, pad], dim=0)
        elif bsz_src > bsz_tgt:
            source = source[:bsz_tgt]

        if len_src < len_tgt:
            pad = torch.zeros(source.size(0), len_tgt - len_src, dim_src, device=source.device)
            source = torch.cat([source, pad], dim=1)
        elif len_src > len_tgt:
            source = source[:, :len_tgt, :]

        return source, target

    def _align_sequence_length(self, states, target_len):
        cur_len = states.size(1)
        if cur_len < target_len:
            pad = torch.zeros(states.size(0), target_len - cur_len, states.size(2), device=states.device)
            states = torch.cat((states, pad), dim=1)
        elif cur_len > target_len:
            states = states[:, :target_len, :]
        return states

    def _align_states_for_fusion(self, source_states, target_states):
        source_states = source_states.to(target_states.device)
        bsz_src, len_src, dim_src = source_states.shape
        bsz_tgt, len_tgt, dim_tgt = target_states.shape

        assert dim_src == dim_tgt, f"Fusion dim mismatch: {dim_src} != {dim_tgt}"

        if bsz_src < bsz_tgt:
            pad = torch.zeros(bsz_tgt - bsz_src, len_src, dim_src, device=target_states.device)
            source_states = torch.cat((source_states, pad), dim=0)
        elif bsz_src > bsz_tgt:
            source_states = source_states[:bsz_tgt]

        if len_src < len_tgt:
            pad = torch.zeros(source_states.size(0), len_tgt - len_src, dim_src, device=target_states.device)
            source_states = torch.cat((source_states, pad), dim=1)
        elif len_src > len_tgt:
            source_states = source_states[:, :len_tgt, :]

        return source_states

class Mylinear(nn.Module):
    def __init__(self, name, input_size, hidden_size):
        super(Mylinear, self).__init__()
        self._name = name
        self.linear = nn.Linear(in_features=input_size, out_features=hidden_size)
        weights = orthonormal_initializer(hidden_size, input_size)
        self.linear.weight.data = torch.from_numpy(weights)
        self.linear.weight.requires_grad = True
        b = np.zeros(hidden_size, dtype=data_type)
        self.linear.bias.data = torch.from_numpy(b)
        self.linear.bias.requires_grad = True

    @property
    def name(self):
        return self._name

    def forward(self, lstm_out):
        y = self.linear(lstm_out)
        return y

        y = F.softmax(y, dim=2)
        print("softmax:", y.size())
        y = (shared_lstm_out.unsqueeze(-1) @ y.unsqueeze(-2)).sum(-1)
        print("after multiply and sum: ", y.size())
        print("shared_lstm_out", shared_lstm_out.size())
        # y = torch.mul(y, shared_lstm_out)
        return y


class EncDomain(nn.Module):
    def __init__(self, name, input_size, hidden_size, activation=None):
        super(EncDomain, self).__init__()
        self._name = name
        self.linear = nn.Linear(in_features=input_size, out_features=input_size)
        weights = orthonormal_initializer(input_size, input_size)
        self.linear.weight.data = torch.from_numpy(weights)
        self.linear.weight.requires_grad = True

        self._activate = (activation or (lambda x: x))
        assert (callable(self._activate))

        self.linear1 = nn.Linear(in_features=input_size, out_features=hidden_size)
        weights1 = orthonormal_initializer(hidden_size, input_size)
        self.linear1.weight.data = torch.from_numpy(weights1)
        self.linear1.weight.requires_grad = True

    @property
    def name(self):
        return self._name

    def forward(self, shared_lstm_out):
        # y = self.linear1(self._activate(self.linear(shared_lstm_out)))
        y = self.linear1(self._activate(shared_lstm_out))
        y = F.softmax(y, dim=2)
        print("softmax:", y.size())
        y = (shared_lstm_out.unsqueeze(-1) @ y.unsqueeze(-2)).sum(-1)
        print("after multiply and sum: ", y.size())
        print("shared_lstm_out", shared_lstm_out.size())
        # y = torch.mul(y, shared_lstm_out)
        return y


class GateLSTMs(nn.Module):
    def __init__(self, name, input_size, hidden_size, activation=None):
        super(GateLSTMs, self).__init__()
        self._name = name
        self.linear = nn.Linear(in_features=input_size, out_features=hidden_size)
        weights = orthonormal_initializer(hidden_size, input_size)
        self.linear.weight.data = torch.from_numpy(weights)
        self.linear.weight.requires_grad = True
        b = np.zeros(hidden_size, dtype=data_type)
        self.linear.bias.data = torch.from_numpy(b)
        self.linear.bias.requires_grad = True

        self._activate = (activation or (lambda x: x))
        assert (callable(self._activate))

        self.linear1 = nn.Linear(in_features=input_size, out_features=hidden_size)
        weights1 = orthonormal_initializer(hidden_size, input_size)
        self.linear1.weight.data = torch.from_numpy(weights1)
        self.linear1.weight.requires_grad = True

    @property
    def name(self):
        return self._name

    def forward(self, shared_lstm_out, private_lstm_out):
        # y1 = torch.cat((shared_lstm_out, private_lstm_out), dim=2)
        # g = self._activate(self.linear(y1))
        # y = torch.mul(g,shared_lstm_out) + torch.mul((1-g), private_lstm_out)
        y1 = self._activate(self.linear1(shared_lstm_out) + self.linear(private_lstm_out))
        y = torch.mul(y1, private_lstm_out)
        return y


class MLPLayer(nn.Module):
    def __init__(self, name, input_size, hidden_size, activation=None):
        super(MLPLayer, self).__init__()
        self._name = name
        self.linear = nn.Linear(in_features=input_size, out_features=hidden_size)
        weights = orthonormal_initializer(hidden_size, input_size)
        self.linear.weight.data = torch.from_numpy(weights)
        self.linear.weight.requires_grad = True
        b = np.zeros(hidden_size, dtype=data_type)
        self.linear.bias.data = torch.from_numpy(b)
        self.linear.bias.requires_grad = True

        self._activate = (activation or (lambda x: x))
        assert (callable(self._activate))

    @property
    def name(self):
        return self._name

    def forward(self, x):
        y = self.linear(x)
        return self._activate(y)


class BiAffineLayer(nn.Module):
    def __init__(self, name, in1_dim, in2_dim, out_dim, bias_dim=(1, 1)):
        super(BiAffineLayer, self).__init__()
        self._name = name
        self._in1_dim = in1_dim
        self._in2_dim = in2_dim
        self._out_dim = out_dim
        self._bias_dim = bias_dim
        self._in1_dim_w_bias = in1_dim + bias_dim[0]
        self._in2_dim_w_bias = in2_dim + bias_dim[1]
        self._linear_out_dim_w_bias = out_dim * self._in2_dim_w_bias
        self._linear_layer = nn.Linear(in_features=self._in1_dim_w_bias,
                                       out_features=self._linear_out_dim_w_bias,
                                       bias=False)
        linear_weights = np.zeros((self._linear_out_dim_w_bias, self._in1_dim_w_bias), dtype=data_type)
        self._linear_layer.weight.data = torch.from_numpy(linear_weights)
        self._linear_layer.weight.requires_grad = True

    @property
    def name(self):
        return self._name

    def forward(self, input1, input2):
        batch_size, len1, dim1 = input1.size()
        batch_size2, len2, dim2 = input2.size()
        assert (batch_size == batch_size2)
        assert (len1 == len2)
        assert (dim1 == self._in1_dim and dim2 == self._in2_dim)

        if self._bias_dim[0] > 0:
            ones = input1.new_full((batch_size, len1, self._bias_dim[0]), 1)
            input1 = torch.cat((input1, ones), dim=2)
        if self._bias_dim[1] > 0:
            ones = input2.new_full((batch_size, len2, self._bias_dim[1]), 1)
            input2 = torch.cat((input2, ones), dim=2)

        affine = self._linear_layer(input1)
        affine = affine.view(batch_size, len1 * self._out_dim, self._in2_dim_w_bias)  # batch len1*L dim2
        input2 = input2.transpose(1, 2)  # -> batch dim2 len2

        bi_affine = torch.bmm(affine, input2).transpose(1, 2)  # batch len2 len1*L; batch matrix multiplication
        return bi_affine.contiguous().view(batch_size, len2, len1, self._out_dim)

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + 'in1_features=' + str(self._in1_dim) \
               + ', in2_features=' + str(self._in2_dim) \
               + ', out_features=' + str(self._out_dim) + ')'


class MyLSTM(nn.Module):
    """A module that runs multiple steps of LSTM."""

    def __init__(self, name, input_size, hidden_size, num_layers=1,
                 bidirectional=False, dropout_in=0, dropout_out=0, is_fine_tune=True):
        super(MyLSTM, self).__init__()
        self._name = name
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.dropout_in = dropout_in
        self.dropout_out = dropout_out
        for drop in (self.dropout_in, self.dropout_out):
            assert (-1e-3 <= drop <= 1 + 1e-3)
        self.num_directions = 2 if bidirectional else 1

        self.f_cells = []
        self.b_cells = []
        for i_layer in range(self.num_layers):
            layer_input_size = (input_size if i_layer == 0 else hidden_size * self.num_directions)
            for i_dir in range(self.num_directions):
                cells = (self.f_cells if i_dir == 0 else self.b_cells)
                cells.append(nn.LSTMCell(input_size=layer_input_size, hidden_size=hidden_size))
                weights = orthonormal_initializer(4 * self.hidden_size, self.hidden_size + layer_input_size)
                weights_h, weights_x = weights[:, :self.hidden_size], weights[:, self.hidden_size:]
                cells[i_layer].weight_ih.data = torch.from_numpy(weights_x)
                cells[i_layer].weight_hh.data = torch.from_numpy(weights_h)
                nn.init.constant_(cells[i_layer].bias_ih, 0)
                nn.init.constant_(cells[i_layer].bias_hh, 0)
                for param in cells[i_layer].parameters():
                    param.requires_grad = is_fine_tune
        # properly register modules in [], in order to be visible to Module-related methods
        # You can also setattr(self, name, object) for all
        self.f_cells = torch.nn.ModuleList(self.f_cells)
        self.b_cells = torch.nn.ModuleList(self.b_cells)

    @property
    def name(self):
        return self._name

    '''
    Zhenghua: 
    in_drop_masks: drop inputs (embeddings or previous-layer LSTM hidden output (shared for one sequence) 
    shared hid_drop_masks_for_next_timestamp: drop hidden output only for the next timestamp; (shared for one sequence)
                                     DO NOT drop hidden output for the next-layer LSTM (in_drop_mask will do this)
                                      or MLP (a separate shared dropout operation)
    '''

    @staticmethod
    def _forward_rnn(cell, x, masks, initial, h_zero, in_drop_masks, hid_drop_masks_for_next_timestamp, is_backward):
        max_time = x.size(0)  # length batch dim
        output = []
        hx = (initial, h_zero)  # ??? What if I want to use an initial vector than can be tuned?
        for t in range(max_time):
            if is_backward:
                t = max_time - t - 1
            input_i = x[t]
            if in_drop_masks is not None:
                input_i = input_i * in_drop_masks
            h_next, c_next = cell(input=input_i, hx=hx)
            # padding mask
            h_next = h_next * masks[t]  # + h_zero[0]*(1-masks[t])  # element-wise multiply; broadcast
            c_next = c_next * masks[t]  # + h_zero[1]*(1-masks[t])
            output.append(h_next)  # NO drop for now
            if hid_drop_masks_for_next_timestamp is not None:
                h_next = h_next * hid_drop_masks_for_next_timestamp
            hx = (h_next, c_next)
        if is_backward:
            output.reverse()
        output = torch.stack(output, 0)
        return output  # , hx

    def forward(self, x, masks, initial=None, is_training=True):
        max_time, batch_size, input_size = x.size()
        assert (self.input_size == input_size)

        h_zero = x.new_zeros((batch_size, self.hidden_size))
        if initial is None:
            initial = h_zero

        # h_n, c_n = [], []
        for layer in range(self.num_layers):
            in_drop_mask, hid_drop_mask, hid_drop_mask_b = None, None, None
            if self.training and self.dropout_in > 1e-3:
                in_drop_mask = compose_drop_mask(x, (batch_size, x.size(2)), self.dropout_in) \
                               / (1 - self.dropout_in)

            if self.training and self.dropout_out > 1e-3:
                hid_drop_mask = compose_drop_mask(x, (batch_size, self.hidden_size), self.dropout_out) \
                                / (1 - self.dropout_out)
                if self.bidirectional:
                    hid_drop_mask_b = compose_drop_mask(x, (batch_size, self.hidden_size), self.dropout_out) \
                                      / (1 - self.dropout_out)

            # , (layer_h_n, layer_c_n) = \
            layer_output = \
                MyLSTM._forward_rnn(cell=self.f_cells[layer], x=x, masks=masks, initial=initial, h_zero=h_zero,
                                    in_drop_masks=in_drop_mask, hid_drop_masks_for_next_timestamp=hid_drop_mask,
                                    is_backward=False)

            #  only share input_dropout
            if self.bidirectional:
                b_layer_output = \
                    MyLSTM._forward_rnn(cell=self.b_cells[layer], x=x, masks=masks, initial=initial, h_zero=h_zero,
                                        in_drop_masks=in_drop_mask, hid_drop_masks_for_next_timestamp=hid_drop_mask_b,
                                        is_backward=True)
            #  , (b_layer_h_n, b_layer_c_n) = \
            # h_n.append(torch.cat([layer_h_n, b_layer_h_n], 1) if self.bidirectional else layer_h_n)
            # c_n.append(torch.cat([layer_c_n, b_layer_c_n], 1) if self.bidirectional else layer_c_n)
            x = torch.cat([layer_output, b_layer_output], 2) if self.bidirectional else layer_output

        # h_n = torch.stack(h_n, 0)
        # c_n = torch.stack(c_n, 0)

        return x  # , (h_n, c_n)
