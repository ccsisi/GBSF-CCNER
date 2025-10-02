import torch
import torch.nn as nn
class CrossEntropyBoundSmoothLoss(nn.Module):
    def __init__(self, e, d, bound_ids, batch_size, seq_len, label_num, device='cuda'):
        super().__init__()
        self.e = e
        self.d = d
        self.bound_ids = bound_ids
        self.logsoftmax = nn.LogSoftmax(dim=1)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.label_num = label_num
        self.device = device
    def forward(self, logits, label_ids):#创建平滑标签（动态调整和调整分布）
        log_probs = self.logsoftmax(logits)  #[batch, seq_len, num_label]
        #创建一个全零张量 targets，并通过 scatter_ 方法将真实标签的位置设置为1
        targets = torch.zeros(log_probs.size()).to(self.device).scatter_(1, label_ids.unsqueeze(1), 1) #[batch*seqlen, num_label]

        split_size = []
        for i in range(self.batch_size):
            split_size.append(self.seq_len)
        split_size = tuple(split_size)
        splits = torch.split(targets, split_size, dim=0)

        index = torch.LongTensor(self.bound_ids).to(self.device)
        #创建一个边界掩码 bound_mask，用于标识哪些标签是边界标签
        bound_mask = torch.zeros(self.label_num, self.seq_len).to(self.device)
        bound_mask = bound_mask.index_fill(0, index, 1)
        smoothed_splits = []
        for i in range(len(splits)):
            label_tensor = splits[i].clone().t()
            masked_tensor = label_tensor*bound_mask
            indexs = torch.nonzero(masked_tensor).to('cpu').numpy()

            ones_tensor = torch.ones(masked_tensor.size()).to(self.device)
            zeros_tensor = torch.zeros(masked_tensor.size()).to(self.device)
            reversed_mask = torch.where(bound_mask==1, zeros_tensor, ones_tensor)
            reversed_mask = label_tensor*reversed_mask
            #对于每个边界标签，根据设定的范围 d 进行局部平滑处理
            for ind in indexs:
                low = max(0, ind[1]-self.d)
                high = min(masked_tensor.size(1)-1, ind[1]+self.d)
                for j in range(low, high+1):
                    if j!=ind[1]:
                        masked_tensor[ind[0], j] = self.e/(high - low)
                masked_tensor[ind[0],ind[1]] = 1-self.e
            smoothed_splits.append((masked_tensor + reversed_mask).t())
        smoothed_splits = torch.stack(tuple(smoothed_splits), dim=0)
        smoothed_splits = smoothed_splits.view(-1,self.label_num) 
        loss=(-smoothed_splits*log_probs).mean(0).sum() # 计算交叉熵损失
        return loss

class CrossEntropyBoundSmoothLoss_ScaleAverage(nn.Module):
    def __init__(self, e, d, bound_ids, batch_size, seq_len, label_num, device='cuda'):
        super().__init__()
        self.e = e
        self.d = d
        self.bound_ids = bound_ids
        self.logsoftmax = nn.LogSoftmax(dim=1)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.label_num = label_num
        self.device = device

    def calculate_sentence_complexity(self, label_tensor):
        """Calculate sentence complexity based on entity density and distribution"""
        # Ensure bound_ids are within valid range
        valid_bound_ids = [idx for idx in self.bound_ids if idx < label_tensor.size(1)]
        if not valid_bound_ids:
            return torch.tensor(0.0, device=self.device)
            
        # Count the number of entity tokens
        entity_count = torch.sum(label_tensor[:, valid_bound_ids], dim=1)
        
        # Calculate the average distance between entities
        entity_positions = []
        for idx in valid_bound_ids:
            pos = torch.nonzero(label_tensor[:, idx])
            if len(pos) > 0:
                entity_positions.append(pos)
        
        if entity_positions:
            entity_positions = torch.cat(entity_positions, dim=0)
            if len(entity_positions) > 1:
                # Ensure we have the correct dimensions
                if entity_positions.dim() == 2 and entity_positions.size(1) >= 2:
                    distances = torch.diff(entity_positions[:, 1])
                    avg_distance = torch.mean(distances.float())
                else:
                    avg_distance = torch.tensor(self.seq_len, device=self.device)
            else:
                avg_distance = torch.tensor(self.seq_len, device=self.device)
        else:
            avg_distance = torch.tensor(self.seq_len, device=self.device)
            
        # Complexity score: higher for more entities and smaller distances
        complexity = entity_count / (avg_distance + 1)
        # Return the mean complexity across all tokens
        return torch.mean(complexity)

    def get_normal_weights(self, d, position, seq_len):
        """Generate normal distribution weights for smoothing"""
        x = torch.arange(seq_len, device=self.device)
        weights = torch.exp(-0.5 * ((x - position) / d) ** 2)
        # Normalize weights
        weights = weights / weights.sum()
        return weights

    def forward(self, logits, label_ids):
        log_probs = self.logsoftmax(logits)
        targets = torch.zeros(log_probs.size()).to(self.device).scatter_(1, label_ids.unsqueeze(1), 1)

        split_size = []
        for i in range(self.batch_size):
            split_size.append(self.seq_len)
        split_size = tuple(split_size)
        splits = torch.split(targets, split_size, dim=0)

        index = torch.LongTensor(self.bound_ids).to(self.device)
        bound_mask = torch.zeros(self.label_num, self.seq_len).to(self.device)
        bound_mask = bound_mask.index_fill(0, index, 1)
        smoothed_splits = []

        for i in range(len(splits)):
            label_tensor = splits[i].clone().t()
            masked_tensor = label_tensor * bound_mask
            indexs = torch.nonzero(masked_tensor).to('cpu').numpy()

            # Calculate sentence complexity
            complexity = self.calculate_sentence_complexity(label_tensor)
            # Adjust window size based on complexity
            dynamic_d = max(1, int(self.d * (1 - complexity.item() / self.seq_len)))

            ones_tensor = torch.ones(masked_tensor.size()).to(self.device)
            zeros_tensor = torch.zeros(masked_tensor.size()).to(self.device)
            reversed_mask = torch.where(bound_mask==1, zeros_tensor, ones_tensor)
            reversed_mask = label_tensor * reversed_mask

            for ind in indexs:
                # Get normal distribution weights
                weights = self.get_normal_weights(dynamic_d, ind[1], self.seq_len)
                # Apply smoothing with normal distribution
                for j in range(self.seq_len):
                    if j != ind[1]:
                        masked_tensor[ind[0], j] = self.e * weights[j]
                masked_tensor[ind[0], ind[1]] = 1 - self.e

            smoothed_splits.append((masked_tensor + reversed_mask).t())

        smoothed_splits = torch.stack(tuple(smoothed_splits), dim=0)
        smoothed_splits = smoothed_splits.view(-1, self.label_num)
        loss = (-smoothed_splits * log_probs).mean(0).sum()
        return loss

