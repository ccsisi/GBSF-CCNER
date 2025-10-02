from __future__ import absolute_import, division, print_function

import os
import torch
import torch.nn as nn
from pytorch_pretrained_bert.crf import CRF
from pytorch_pretrained_bert.modeling import BertModel

class CWSB(nn.Module):

    def __init__(self, cache_dir, bert_model, num_labels, use_crf=False, prompt_length=10):
        super().__init__()
        self.num_labels = num_labels
        self.prompt_length = prompt_length
        self.bert = BertModel.from_pretrained(bert_model, output_attentions=False, cache_dir=cache_dir)
        
        # Add soft prompt embeddings
        self.prompt_embeddings = nn.Parameter(
            torch.randn(prompt_length, self.bert.config.hidden_size)
        )
        nn.init.uniform_(self.prompt_embeddings, -0.1, 0.1)
        
        self.dropout = nn.Dropout(self.bert.config.hidden_dropout_prob)
        self.fc = nn.Linear(self.bert.config.hidden_size, self.num_labels, bias=False)
        if use_crf:
            self.crf = CRF(tagset_size=self.num_labels-3, gpu=True)
        else:
            self.crf = None

    def forward(self, input_ids, attention_mask=None):
        # Create attention mask if none is provided
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        
        # Get BERT embeddings for input tokens
        batch_size = input_ids.shape[0]
        seq_length = input_ids.shape[1]
        
        # Get word embeddings for input tokens
        word_embeddings = self.bert.embeddings.word_embeddings(input_ids)
        
        # Expand prompt embeddings to batch size
        prompt_emb = self.prompt_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Concatenate prompt and input embeddings
        inputs_embeds = torch.cat([prompt_emb, word_embeddings], dim=1)
        
        # Create attention mask for prompt tokens
        prompt_attention_mask = torch.ones(batch_size, self.prompt_length, 
                                        device=attention_mask.device)
        extended_attention_mask = torch.cat([prompt_attention_mask, attention_mask], dim=1)
        
        # Convert attention mask to the format expected by BERT
        extended_attention_mask = extended_attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        
        # Create head mask
        head_mask = [None] * self.bert.config.num_hidden_layers
        
        # Forward pass through BERT
        # Use the embeddings layer directly with the concatenated embeddings
        sequence_output = self.bert.embeddings(input_ids)
        
        # Add the prompt embeddings to the sequence output
        sequence_output = torch.cat([prompt_emb, sequence_output], dim=1)
        
        encoded_layers = self.bert.encoder(sequence_output,
                                         extended_attention_mask,
                                         output_all_encoded_layers=False,
                                         head_mask=head_mask)
        sequence_output = encoded_layers[-1]
        
        # Apply dropout and classification layer
        logits = self.dropout(sequence_output)
        logits = self.fc(logits)
        
        # Remove prompt tokens from output
        sequence_output = sequence_output[:, self.prompt_length:, :]
        logits = logits[:, self.prompt_length:, :]
        
        # Ensure tensors are contiguous before reshaping
        sequence_output = sequence_output.contiguous()
        logits = logits.contiguous()
        
        return sequence_output, logits

