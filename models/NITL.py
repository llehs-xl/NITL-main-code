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

class NITL(nn.Module):
    def __init__(self, task, data_dim, in_len, seg_len, seg_len2, patch_num2,
                 d_model=512, d_instance=256, use_encoder=True,
                 d_ff=1024, n_heads=8, dropout=0.0,
                 use_llm=False, use_finetune=False, use_group_FC=False,
                 llm_model="GPT2", llm_layers=4,
                 use_hard_prompt=False, use_soft_prompt=False,
                 use_sparse_hard=True, num_rand_blocks=10, global_net="net1",
                 use_global=False,use_random=False, use_inter_network_l1=True, l1_lambda=0.001,
                 device=torch.device('cuda:0')):

        super(NITL, self).__init__()

        self.device = device
        self.task = task

        self.seg_len = seg_len

        self.use_encoder = use_encoder
        self.use_llm = use_llm
        self.use_hard_prompt = use_hard_prompt
        self.use_soft_prompt = use_soft_prompt
        self.use_group_FC = use_group_FC
        self.use_global = use_global
        self.use_random = use_random
        self.use_inter_network_l1 = use_inter_network_l1
        self.l1_lambda = l1_lambda
        self.llm_name=llm_model

        # -------------------------------------- Second patch setup ----------------------------------
        self.seg_len2=seg_len2
        self.patch_num2=patch_num2

        # -------------------------------------- TS Padding -----------------------------------------
        self.pad_in_len = ceil(1.0 * in_len / seg_len) * seg_len
        self.in_len_add = self.pad_in_len - in_len   # pad ts so it divides evenly, e.g. len 4 + 2 = 6 for seg_len 3
        self.patch_num = self.pad_in_len // seg_len  # number of patches

        # -------------------------------------- Soft prompt -----------------------------------------
        self.soft_prompt = nn.Parameter(torch.randn(1, data_dim, 1, seg_len))   #.to(device)  # shared within batch [1, 200, 1, 16], a patch of length seg_len
        self.soft_prompt2= nn.Parameter(torch.randn(1, data_dim, 1, seg_len2))   #.to(device)

        # -------------------------------------- Patch Embedding -----------------------------------------
        self.enc_value_embedding = DSW_embedding(seg_len, d_model) # seg_len, d_model
        self.enc_value_embedding2 = DSW_embedding(seg_len2, d_model)

        if (self.use_soft_prompt is True):
            self.enc_pos_embedding = nn.Parameter(torch.randn(1, data_dim, (self.pad_in_len // seg_len) + 1, d_model))   # position embedding [1, 200, 17, 256], includes soft prompt
            self.enc_pos_embedding2 = nn.Parameter(torch.randn(1, data_dim, self.patch_num2+ 1, d_model))
            self.encoder = Encoder(self.use_encoder, data_dim, d_model, (self.pad_in_len // seg_len) + 1, d_instance, n_heads, d_ff, dropout, use_sparse_hard, data_dim, num_rand_blocks, global_net, use_global,use_random, use_inter_network_l1)
            self.encoder2 = Encoder(self.use_encoder, data_dim, d_model, self.patch_num2+1, d_instance, n_heads, d_ff, dropout, use_sparse_hard, data_dim, num_rand_blocks, global_net, use_global,use_random, use_inter_network_l1)

        else:
            self.enc_pos_embedding = nn.Parameter(torch.randn(1, data_dim, (self.pad_in_len // seg_len), d_model))   # position embedding [1, 200, 17, 256], includes soft prompt
            self.enc_pos_embedding2 = nn.Parameter(torch.randn(1, data_dim, self.patch_num2, d_model))

            self.encoder = Encoder(self.use_encoder, data_dim, d_model, (self.pad_in_len // seg_len), d_instance, n_heads, d_ff, dropout, use_sparse_hard, data_dim, num_rand_blocks, global_net, use_global, use_random,use_inter_network_l1)

            self.encoder2 = Encoder(self.use_encoder, data_dim, d_model, self.patch_num2, d_instance, n_heads, d_ff, dropout, use_sparse_hard, data_dim, num_rand_blocks, global_net, use_global, use_random,use_inter_network_l1)

        self.pre_norm = nn.LayerNorm(d_model)
        self.pre_norm2 = nn.LayerNorm(d_model)

        # -------------------------------------- Encoder -----------------------------------------
        # self.encoder = Encoder(self.use_encoder, data_dim, d_model,(self.pad_in_len // seg_len) + 1, d_instance, n_heads, d_ff, dropout)
        # self.encoder2 = Encoder(self.use_encoder, data_dim, d_model,self.patch_num2+1,d_instance, n_heads, d_ff, dropout)

        # -------------------------------------- LLM and tokenizer -----------------------------------------
        if self.use_llm is True:
            """
            wte: token embedding (50257, 768); wpe: position embedding (1024, 768)
            With inputs_embeds (self.gpt2(inputs_embeds=outputs)), gpt2's wte is not used;
            only position embedding is added.
            With input_ids, token embedding is fetched from wte by id, then position embedding added.
            The pretrained position embedding (1024, 768) is auto-truncated to match inputs_embeds length.
            """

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
                        # load_in_4bit=True
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = LlamaModel.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.llama_config,
                        # load_in_4bit=True
                    )
                try:
                    self.tokenizer = LlamaTokenizer.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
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
                except EnvironmentError:  # downloads model from HF is not already done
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
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif llm_model == 'BERT':
                print(".... using BERT ....")
                #---------------------------LLM Config--------------------------------------
                self.bert_config = BertConfig.from_pretrained(
                    '/data/xule/Projects/Projects4/llm_models/google-bert/bert-base-uncased') # load LLM config, then override below
                self.bert_config.num_hidden_layers = llm_layers  # number of LLM layers to use
                self.bert_config.output_attentions = True        # return attention matrices
                self.bert_config.output_hidden_states = True     # return hidden states of all layers

                #---------------------------LLM Model--------------------------------------
                try:
                    self.llm_model = BertModel.from_pretrained(
                        '/data/xule/Projects/Projects4/llm_models/google-bert/bert-base-uncased', # try loading LLM model locally
                        trust_remote_code=True,      # allow remote code execution (e.g. custom models)
                        local_files_only=True,       # use local files only
                        config=self.bert_config,     # apply custom config
                    )
                except EnvironmentError:         # download from HF if not present locally
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = BertModel.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.bert_config,
                    )

                #---------------------------LLM Tokenizer--------------------------------------
                try:
                    self.tokenizer = BertTokenizer.from_pretrained(                            # try loading tokenizer locally
                        '/data/xule/Projects/Projects4/llm_models/google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # download tokenizer from HF if not present locally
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
                except EnvironmentError:  # downloads model from HF is not already done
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
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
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
                except EnvironmentError:  # downloads model from HF is not already done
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
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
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

        # -------------------------------------- Time Aggregation -----------------------------------------
        self.time_proj = nn.Linear((self.pad_in_len // seg_len) * d_instance, d_instance)  # patch_num * 768, 768
        self.time_proj2 = nn.Linear(self.patch_num2 * d_instance, d_instance)

        # -------------------------------------- Projector -----------------------------------------
        self.predictor = nn.Linear(d_instance, 1)
        self.predictor2 = nn.Linear(d_instance, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_seq, x_seq2, hard_prompt, group_FC_SVD, group_FC_SVD2): # x_seq=(32,256,200)

        #----------------------------- split into first patch type -> [32, 200, 16, 16] -------------------------------------------
        B, T, N = x_seq.shape
        # ------------------------------- padding & patch -------------------------------
        if self.in_len_add != 0: # pad if not enough to split
            x_seq = torch.cat((x_seq[:, :1, :].expand(-1, self.in_len_add, -1), x_seq), dim=1)
        x_seq = rearrange(x_seq, 'b (seg_num seg_len) d -> b d seg_num seg_len', seg_len=self.seg_len)   # rearrange into patches [32, 200, 16, 16]  [b, roi, seg_num, seg_len]

        x_seq2=rearrange(x_seq2,'b seg_num2 seg_len2 d -> b d seg_num2 seg_len2 ')  # [32,200,patch_num2,patch_length2]

        # ------------------------------- cat soft prompt ------------------------------
        if self.use_soft_prompt is True:
            # if (self.use_group_FC is True):
            soft_prompt_add = self.soft_prompt + group_FC_SVD
            soft_prompt2_add = self.soft_prompt2 + group_FC_SVD2

            batch_soft_prompt = soft_prompt_add.expand(B, -1, -1, -1)          # [32, 200, 1, 16] shared patch across batch, (b, roi, 1, seg_len)
            x_seq = torch.cat([batch_soft_prompt, x_seq], dim=2)                # [32, 200, 16+1, 16]   b, roi, seg_num + 1, seg_len

            batch_soft_prompt2 = soft_prompt2_add.expand(B, -1, -1, -1)
            x_seq2 = torch.cat([batch_soft_prompt2, x_seq2], dim=2)         # [32,200,patch_num2+1,patch_length2]

        # ------------------------------- ts & soft prompt embedding -------------------------------
        x_seq = self.enc_value_embedding(x_seq)         # linear projection on last dim [32, 200, 16+1, 16]->[32, 200, 16+1, 256]  b, roi, seg_num + 1, d_model
        x_seq += self.enc_pos_embedding                 # add position embedding [32, 200, 16+1, 256]+[1, 200, 17, 256]->[32, 200, 16+1, 256]
        x_enc = self.pre_norm(x_seq)                     # layer norm [32, 200, 16+1, 256]  b, roi, seg_num + 1, d_model

        x_seq2 = self.enc_value_embedding2(x_seq2)
        x_seq2 += self.enc_pos_embedding2
        x_enc2 = self.pre_norm2(x_seq2)

        # ------------------------------- Region Transformer + ROI Aggregation -------------------------------
        ####################################################AA!!##############################################
        # x_enc = self.encoder(x_enc)  # [32, 200, 16+1, 256]->[32, 17, 768] i.e. [32, 1+16, 768]
        # x_enc2 = self.encoder(x_enc2)

        x_enc, batch_A_1, inter_network_l1_1 = self.encoder(x_enc)  # [32, 200, 16+1, 256]->[32, 17, 768] i.e. [32, 1+16, 768]
        x_enc2, batch_A_2, inter_network_l1_2 = self.encoder2(x_enc2)


        # ------------------------------- hard prompt embedding -------------------------------
        if self.use_hard_prompt is True:
            # tokenize string to ids [32, 197]
            hard_prompt_emb = self.tokenizer(hard_prompt, return_tensors="pt", padding=True, truncation=True,max_length=2048).input_ids
            # ids to embeddings [32, 197]->[32, 197, 768]
            hard_prompt_enc = self.llm_model.get_input_embeddings()(hard_prompt_emb.to(x_enc.device))  # batch, prompt_token, llm_dim
        else:
            hard_prompt_enc = None



        # ------------------------------- cat hard prompt -------------------------------
        if self.use_hard_prompt is True:
            enc = torch.cat([x_enc, hard_prompt_enc], dim=1) # [32, 1+16, 768] cat [32, 197, 768]->[32, 1+16+197, 768]
            enc2 = torch.cat([x_enc2, hard_prompt_enc], dim=1)
        else:
            enc = x_enc
            enc2 = x_enc2


        # ------------------------------- llm -------------------------------
        if self.use_llm is True:
            if self.llm_name == 'T5':
                enc_out = self.llm_model.encoder(inputs_embeds=enc).last_hidden_state
                enc_out2 = self.llm_model.encoder(inputs_embeds=enc2).last_hidden_state
            else:
                enc_out = self.llm_model(inputs_embeds=enc).last_hidden_state  # [32, 17+197, 768]-[32, 17+197, 768]
                enc_out2 = self.llm_model(inputs_embeds=enc2).last_hidden_state
        else:
            enc_out = enc
            enc_out2 = enc2
        # print(f'LLM output enc_out2={enc_out2.shape}')

        # -------------------------------- discard soft and hard prompt -------------------------------
        if self.use_soft_prompt is True:
            enc_out = enc_out[:, 1:self.patch_num + 1, :]    # [32, 1+16+197, 768]->[32,16,768]
            enc_out2 = enc_out2[:, 1:self.patch_num2 + 1, :]
        else:
            enc_out = enc_out[:, :self.patch_num, :]
            enc_out2 = enc_out2[:, :self.patch_num2, :]
        # branch 1 LLM output: (32, 16, 768)
        # branch 2 LLM output: (32, patch_num2, 768)


        # ------------------------------- aggregate time -------------------------------
        enc_out = rearrange(enc_out, 'b seg_num d_ins -> b (seg_num d_ins)')       # [32,16,768]->[32,16*768]
        enc_out = self.time_proj(enc_out)                                          # [32,16*768]-linear->[32,768]

        enc_out2 = rearrange(enc_out2, 'b seg_num d_ins -> b (seg_num d_ins)')
        # print(f' time_proj2 before enc_out2={enc_out2.shape}')
        # print(f' self.time_proj2={self.time_proj2}')
        enc_out2 = self.time_proj2(enc_out2)                                       # [32,768]


        # ------------------------------- predictor -------------------------------
        predict_y = self.predictor(enc_out) # [32,768]-predictor->[32,1]
        predict_y2 = self.predictor2(enc_out2)
        if self.task == "r":
            predict_y = predict_y.reshape(predict_y.shape[0], )

            predict_y2 = predict_y2.reshape(predict_y2.shape[0], )
        else:
            predict_y = self.sigmoid(predict_y)
            predict_y = predict_y.reshape(predict_y.shape[0], )

            predict_y2 = self.sigmoid(predict_y2)
            predict_y2 = predict_y2.reshape(predict_y2.shape[0], )

        return predict_y, predict_y2, enc_out, enc_out2, batch_A_1, batch_A_2, inter_network_l1_1, inter_network_l1_2
