# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import random
import re
import json
import numpy as np
import torch
import torch.nn as nn
from pytorch_pretrained_bert.tokenization import BertTokenizer
from pytorch_pretrained_bert.file_utils import PYTORCH_PRETRAINED_BERT_CACHE
import pickle
import os

class Config(nn.Module): 
    def __init__(self, args):
        super().__init__()
        self.alpha = args.alpha  # balance factor
        self.max_seq_length = args.max_seq_length
        with open('../data/{}/tag.json'.format(args.data_name), 'r', encoding='utf-8') as fp:
            self.label2id = json.load(fp)
        self.id2label = {i:label for label, i in self.label2id.items()}
        self.num_labels = len(self.label2id) + 1  # We do not use 0

        # BERT
        self.output_model_dir = args.output_model_dir
        self.bert_model = args.bert_model
        self.cache_dir = args.cache_dir if args.cache_dir else str(PYTORCH_PRETRAINED_BERT_CACHE)
        

class Process(nn.Module): 

    def __init__(self, config):
        super().__init__()
        self.num_labels = config.num_labels
        self.label2id = config.label2id
        self.max_seq_length = config.max_seq_length
        
        # 根据 BERT 模型路径判断语言
        if 'chinese' in config.bert_model:
            self.is_chinese = True
            self.tokenizer = BertTokenizer.from_pretrained(config.bert_model, do_lower_case=False)
            print("当前处理语言: 中文")
        else:
            self.is_chinese = False
            self.tokenizer = BertTokenizer.from_pretrained(config.bert_model, do_lower_case=True)
            print("当前处理语言: 英文")

    def load_data(self, data_path, do_predict=False):
        return self.read_ner_data(data_path)

    def convert_examples_to_features(self, examples, entity_weight, context_weight, use_adaptive_weight):
        # Calculate max sequence length based on tokenized length
        max_seq_length = 0
        for (tokens, labels) in examples:
            current_length = 2  # [CLS] and [SEP]
            for token in tokens:
                word_tokens = self.tokenizer.tokenize(token)
                current_length += len(word_tokens)
            max_seq_length = max(max_seq_length, current_length)
        max_seq_length = min(max_seq_length, self.max_seq_length)
        
        features = []
        for (tokens, labels) in examples:   
            ntokens = []
            label_ids = []
            weights = []
            
            entity_token_count = 0
            context_token_count = 0

            ntokens.append("[CLS]")
            label_ids.append(self.label2id["[CLS]"])
            weights.append(1)

            for i, token in enumerate(tokens):
                # Tokenize each word using BERT tokenizer
                word_tokens = self.tokenizer.tokenize(token)
                if len(word_tokens) == 0:
                    continue
                    
                # Add the first token of the word
                ntokens.append(word_tokens[0])
                label_ids.append(self.label2id[labels[i]])
                
                # Add the remaining tokens with the same label
                for _ in word_tokens[1:]:
                    ntokens.append(_)
                    label_ids.append(self.label2id[labels[i]])
                
                if labels[i] != 'O':
                    entity_token_count += 1
                    if not use_adaptive_weight:
                        weights.extend([entity_weight] * len(word_tokens))
                else:
                    context_token_count += 1
                    if not use_adaptive_weight:
                        weights.extend([context_weight] * len(word_tokens))
            
            if use_adaptive_weight:
                if entity_token_count != 0 and context_token_count != 0:
                    context_weight = entity_weight * entity_token_count / (context_token_count * 1.0)
                elif entity_token_count == 0:
                    context_weight = 1.0
                else:
                    context_weight = entity_weight
                
                for i, token in enumerate(tokens):
                    word_tokens = self.tokenizer.tokenize(token)
                    if len(word_tokens) == 0:
                        continue
                    if labels[i] != 'O':
                        weights.extend([entity_weight] * len(word_tokens))
                    else:
                        weights.extend([context_weight] * len(word_tokens))

            ntokens.append("[SEP]")
            label_ids.append(self.label2id["[SEP]"])
            weights.append(1)

            input_ids = self.tokenizer.convert_tokens_to_ids(ntokens)
            input_mask = [1] * len(input_ids)

            # Truncate if necessary
            if len(input_ids) > max_seq_length:
                input_ids = input_ids[:max_seq_length]
                label_ids = label_ids[:max_seq_length]
                input_mask = input_mask[:max_seq_length]
                weights = weights[:max_seq_length]

            # Pad if necessary
            while len(input_ids) < max_seq_length:
                input_ids.append(0)
                label_ids.append(0)
                input_mask.append(0)
                weights.append(0)

            features.append((input_ids, label_ids, input_mask, weights, entity_token_count, context_token_count))
        return features

    def feature2input(self, device, feature):
        input_ids = torch.tensor([f[0] for f in feature], dtype=torch.long).to(device)
        label_ids = torch.tensor([f[1] for f in feature], dtype=torch.long).to(device)
        input_mask = torch.tensor([f[2] for f in feature], dtype=torch.long).to(device)
        weights = torch.tensor([f[3] for f in feature], dtype=torch.float).to(device)
        entity_token_count = torch.tensor([f[4] for f in feature], dtype=torch.long).to(device)
        context_token_count = torch.tensor([f[5] for f in feature], dtype=torch.long).to(device)
        return input_ids, label_ids, input_mask, weights, entity_token_count, context_token_count

    def get_entity_dict_drop(self, data_path):
        f = open(data_path, 'r', encoding='utf-8')
        print(f"data path: {data_path}")
        entity = ''
        entity_dict = {}
        entity_type = None
        text = []
        texts = []
        label = []
        labels = []
        for line in f:
            line = line.strip()
            if len(line)<3:
                if len(text)>0:
                    texts.append(text)
                    labels.append(label)
                    text = []
                    label = []
            else:
                splits = line.split('\t')
                text.append(splits[0])
                label.append(splits[1])
        print(f"total sentences: {len(texts)}")
        print(f"total words: {len(text)}")
        print(f"total labels: {len(labels)}")
        if len(text)>0:
            texts.append(text)
            labels.append(label)
        count_wrong_entity = 0
        for i in range(len(texts)):
            include_entity = False
            for j in range(len(labels[i])):
                if labels[i][j]!='O':
                    include_entity = True
                    break
            wrong_entity = False
            for j in range(1, len(labels[i])):
                if 'M-' in labels[i][j] and 'O'==labels[i][j-1]:
                    wrong_entity = True
                    count_wrong_entity += 1
                    break
                if (labels[i][j][2:]!=labels[i][j-1][2:]) and 'M-' in labels[i][j] and 'M-' in labels[i][j-1]:
                    wrong_entity = True
                    count_wrong_entity += 1
                    break
            if include_entity==True and wrong_entity==False:
                for j in range(len(texts[i])):
                    try:
                        labels[i][j]
                    except IndexError:
                        print(f"labels[i]: {labels[i]}")
                        print(f"len(labels[i]): {len(labels[i])}")
                        print(f"i: {i}, j: {j}, len(texts[i]): {len(texts[i])}")
                        print(f"line: {line}")
                        print(f"texts[i]: {texts[i]}")
                        import sys
                        sys.exit(0)
                    if 'B-' in labels[i][j] or 'M-' in labels[i][j]:
                        entity += texts[i][j]
                        entity_type = labels[i][j][2:]
                    else:
                        if 'E-' in labels[i][j] or 'S-' in labels[i][j]:
                            entity += texts[i][j]
                            entity_type = labels[i][j][2:]
                            if entity_type is not None and entity!='':
                                if entity_type in entity_dict.keys():
                                    entity_dict[entity_type].append(entity)
                                else:
                                    entity_dict[entity_type] = [entity]
                            entity = ''
                            entity_type = None
        for k,v in entity_dict.items():
            entities = entity_dict[k]
            tuple_List = []
            temp = {}
            new_list = []
            for e in entities:
                if e in temp.keys():
                    temp[e][1] += 1
                else:
                    temp[e] = [len(e), 0]
            for a,b in temp.items():
                tuple_List.append([a,b[0],b[1]])
            tuple_List = sorted(tuple_List, key=lambda x: (x[1], -x[2]))
            for [entity, length, cipin] in tuple_List:
                new_list.append(entity)
            entity_dict[k] = new_list
        file = open('./entity_dict_drop.pickle', 'wb')
        pickle.dump(entity_dict, file)
        file.close()
        return
    
    def read_ner_data(self, data_path, mode='train', read_drop = True, shuffle_dict = False):
        f = open(data_path, 'r', encoding='utf-8')
        data = []
        sentence = []
        label = []
        
        # 添加调试信息
        print(f"Reading data from: {data_path}")
        print(f"Available labels: {self.label2id.keys()}")
        
        for line in f:
            line = line.strip('\n')
            if len(line) < 1:  # Empty line indicates sentence boundary
                if len(sentence) > 0:
                    data.append((sentence, label))
                    sentence = []
                    label = []
                continue
                
            try:
                splits = line.split()
                if len(splits) >= 2:
                    word = splits[0]
                    tag = splits[-1]
                    # 添加调试信息
                    if tag not in self.label2id:
                        print(f"Warning: Unknown tag '{tag}' found in data")
                    sentence.append(word)
                    label.append(tag)
            except IndexError:
                print(f"Warning: Skipping malformed line: {line}")
                continue
                
        # 添加调试信息
        print(f"Loaded {len(data)} sentences")
        if len(data) > 0:
            print(f"Sample sentence: {data[0]}")
        
        return data

def dev_ner(config, model, process, args, eval_examples):
    model.eval()
    y_true = []
    y_pred = []
    
    # 添加调试信息
    print(f"Evaluating {len(eval_examples)} examples")
    
    for start_index in range(0, len(eval_examples), args.eval_batch_size):
        eval_batch_examples = eval_examples[start_index: min(start_index + args.eval_batch_size,
                                                            len(eval_examples))]
        eval_features = process.convert_examples_to_features(eval_batch_examples, args.entity_weight, args.context_weight, args.use_adaptive_weight)  
        input_ids, label_ids, input_mask, weights, entity_token_count, context_token_count = process.feature2input(device, eval_features)
        
    



