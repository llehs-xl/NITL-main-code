import os

import torch
import torch.nn as nn
from einops import rearrange

from models.embed import DSW_embedding
from models.encoder import Encoder

from transformers import LlamaConfig, LlamaModel, LlamaTokenizer
from transformers import GPT2Config, GPT2Model, GPT2Tokenizer
from transformers import BertConfig, BertModel, BertTokenizer
from transformers import RobertaConfig, RobertaTokenizer, RobertaModel
from transformers import T5Config, T5Tokenizer, T5Model

from math import ceil
import scipy.io as sio
import numpy as np

class NITLSingle(nn.Module):
    def __init__(self, task, data_dim, in_len, seg_len,
                 d_model=512, d_instance=256, use_encoder=True,
                 d_ff=1024, n_heads=8, dropout=0.0,
                 use_llm=False, use_finetune=False, use_group_FC=False,
                 llm_model="GPT2", llm_layers=4,
                 use_hard_prompt=False, use_soft_prompt=False,
                 use_sparse_hard=True, num_rand_blocks=10, global_net="net1",
                 use_global=False, use_random=False, use_inter_network_l1=True, l1_lambda=0.001,
                 device=torch.device('cuda:0')):

        super(NITLSingle, self).__init__()

        self.device = device
        self.task = task

        self.seg_len = seg_len

        self.use_encoder = use_encoder
        self.use_llm = use_llm
        self.use_hard_prompt = use_hard_prompt
        self.use_soft_prompt = use_soft_prompt
        self.use_group_FC = use_group_FC
        self.use_global = use_global
        self.use_inter_network_l1 = use_inter_network_l1
        self.l1_lambda = l1_lambda

        self.pad_in_len = ceil(1.0 * in_len / seg_len) * seg_len
        self.in_len_add = self.pad_in_len - in_len
        self.patch_num = self.pad_in_len // seg_len

        self.soft_prompt = nn.Parameter(torch.randn(1, data_dim, 1, seg_len)).to(device)

        self.enc_value_embedding = DSW_embedding(seg_len, d_model)
        self.pre_norm = nn.LayerNorm(d_model)

        if (self.use_soft_prompt is True):
            self.enc_pos_embedding = nn.Parameter(torch.randn(1, data_dim, (self.pad_in_len // seg_len) + 1, d_model))
            self.encoder = Encoder(self.use_encoder, data_dim, d_model, (self.pad_in_len // seg_len) + 1, d_instance, n_heads, d_ff, dropout, use_sparse_hard, data_dim, num_rand_blocks, global_net, use_global,use_random, use_inter_network_l1)
        else:
            self.enc_pos_embedding = nn.Parameter(torch.randn(1, data_dim, (self.pad_in_len // seg_len), d_model))
            self.encoder = Encoder(self.use_encoder, data_dim, d_model, (self.pad_in_len // seg_len), d_instance, n_heads, d_ff, dropout, use_sparse_hard, data_dim, num_rand_blocks, global_net, use_global, use_random,use_inter_network_l1)

        if use_llm is True:
            if llm_model == 'LLAMA':
                print(".... using LLAMA ....")
                self.llama_config = LlamaConfig.from_pretrained(
                    '/data/xule/Projects/Projects4/llm_models/huggyllama/llama-7b')
                self.llama_config.num_hidden_layers = llm_layers
                self.llama_config.output_attentions = True
                self.llama_config.output_hidden_states = True
                try:
                    self.llm_model = LlamaModel.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.llama_config,
                    )
                except EnvironmentError:
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = LlamaModel.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.llama_config,
                    )
                try:
                    self.tokenizer = LlamaTokenizer.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = LlamaTokenizer.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif llm_model == 'GPT2':
                print(".... using GPT2 ....")
                self.gpt2_config = GPT2Config.from_pretrained(
                    '/data/xule/Projects/Projects4/llm_models/openai-community/gpt2')
                self.gpt2_config.num_hidden_layers = llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except EnvironmentError:
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )

                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif llm_model == 'BERT':
                print(".... using BERT ....")
                self.bert_config = BertConfig.from_pretrained(
                    '/data/xule/Projects/Projects4/llm_models/google-bert/bert-base-uncased')
                self.bert_config.num_hidden_layers = llm_layers
                self.bert_config.output_attentions = True
                self.bert_config.output_hidden_states = True
                
                try:
                    self.llm_model = BertModel.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.bert_config,
                    )
                except EnvironmentError:
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = BertModel.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.bert_config,
                    )
                
                try:
                    self.tokenizer = BertTokenizer.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = BertTokenizer.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif llm_model == 'RoBERTa':
                print(".... using RoBERTa ....")
                self.roberta_config = RobertaConfig.from_pretrained(
                    '/data/xule/Projects/Projects4/llm_models/facebookAI/roberta-base')

                self.roberta_config.num_hidden_layers = llm_layers
                self.roberta_config.output_attentions = True
                self.roberta_config.output_hidden_states = True
                try:
                    self.llm_model = RobertaModel.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/facebookAI/roberta-base',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.roberta_config,
                    )
                except EnvironmentError:
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = RobertaModel.from_pretrained(
                        'facebookAI/roberta-base',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.roberta_config,
                    )

                try:
                    self.tokenizer = RobertaTokenizer.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/facebookAI/roberta-base',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = RobertaTokenizer.from_pretrained(
                        'facebookAI/roberta-base',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif llm_model == 'T5':
                print(".... using T5 ....")
                self.t5_config = T5Config.from_pretrained('/data/xule/Projects/Projects4/llm_models/google-t5/t5-base')

                self.t5_config.num_hidden_layers = llm_layers
                self.t5_config.output_attentions = True
                self.t5_config.output_hidden_states = True
                try:
                    self.llm_model = T5Model.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/google-t5/t5-base',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.t5_config,
                    )
                except EnvironmentError:
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = T5Model.from_pretrained(
                        'google-t5/t5-base',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.t5_config,
                    )

                try:
                    self.tokenizer = T5Tokenizer.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/google-t5/t5-base',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = T5Tokenizer.from_pretrained(
                        'google-t5/t5-base',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            else:
                raise Exception('LLM model is not defined')

            if self.tokenizer.eos_token:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                pad_token = '[PAD]'
                self.tokenizer.add_special_tokens({'pad_token': pad_token})
                self.tokenizer.pad_token = pad_token

            for i, (name, param) in enumerate(self.llm_model.named_parameters()):
                if use_finetune is True:
                    if 'ln' in name or 'wpe' in name:
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
                else:
                    param.requires_grad = False

        self.time_proj = nn.Linear((self.pad_in_len // seg_len) * d_instance, d_instance)

        self.predictor = nn.Linear(d_instance, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_seq, x_seq2, hard_prompt, group_FC_SVD, group_FC_SVD2):

        B, T, N = x_seq.shape
        if self.in_len_add != 0:
            x_seq = torch.cat((x_seq[:, :1, :].expand(-1, self.in_len_add, -1), x_seq), dim=1)
        x_seq = rearrange(x_seq, 'b (seg_num seg_len) d -> b d seg_num seg_len', seg_len=self.seg_len)
        
 
        if self.use_soft_prompt is True:
            soft_prompt_add = self.soft_prompt+group_FC_SVD
            batch_soft_prompt = soft_prompt_add.expand(B, -1, -1, -1)
            x_seq = torch.cat([batch_soft_prompt, x_seq], dim=2)

        x_seq = self.enc_value_embedding(x_seq)
        x_seq += self.enc_pos_embedding
        x_enc = self.pre_norm(x_seq)

        x_enc, batch_A_1, inter_network_l1 = self.encoder(x_enc)

        if self.use_hard_prompt is True:
            hard_prompt_emb = self.tokenizer(hard_prompt, return_tensors="pt", padding=True, truncation=True,max_length=2048).input_ids
            hard_prompt_enc = self.llm_model.get_input_embeddings()(hard_prompt_emb.to(x_enc.device))
        else:
            hard_prompt_enc = None

        if self.use_hard_prompt is True:
            enc = torch.cat([x_enc, hard_prompt_enc], dim=1)
        else:
            enc = x_enc

        if self.use_llm is True:
            enc_out = self.llm_model(inputs_embeds=enc).last_hidden_state
        else:
            enc_out = enc

        if self.use_soft_prompt is True:
            enc_out = enc_out[:, 1:self.patch_num + 1, :]
        else:
            enc_out = enc_out[:, :self.patch_num, :]

        enc_out = rearrange(enc_out, 'b seg_num d_ins -> b (seg_num d_ins)')
        enc_out = self.time_proj(enc_out)

        predict_y = self.predictor(enc_out)
        if self.task == "r":
            predict_y = predict_y.reshape(predict_y.shape[0], )
        else:
            predict_y = self.sigmoid(predict_y)
            predict_y = predict_y.reshape(predict_y.shape[0], ) 
        
        return predict_y, None, enc_out, None, batch_A_1, batch_A_1, inter_network_l1, None
