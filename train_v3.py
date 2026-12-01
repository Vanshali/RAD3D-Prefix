from transformers import AutoTokenizer, AutoModelForCausalLM, AdamW, get_linear_schedule_with_warmup
import pickle
import torch
import sys
from torch import nn
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import os
from typing import Tuple, Optional, Union
from torch.nn import functional as nnf
import pandas as pd
import re
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

MAX_CAPTION_LENGTH = 1000
PREFIX_LENGTH = 10
MODEL_ID = "meta-llama/Llama-3.2-1B"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
# Add pad token to the tokenizer to be eos token
tokenizer.pad_token = tokenizer.eos_token



def collate_fn(batch):
    prefix, captions = zip(*batch)
    prefix = torch.stack([torch.tensor(p) for p in prefix])
    batch_size = len(captions)
    # Add eos token to the caption
    captions = [x + tokenizer.eos_token for x in captions]
    output = tokenizer.batch_encode_plus(captions, padding=True, truncation=True, max_length=MAX_CAPTION_LENGTH, return_tensors='pt')
    
    to_append = torch.ones((batch_size, PREFIX_LENGTH))
    return prefix, output['input_ids'], torch.cat((to_append, output['attention_mask']), dim=1)
    
                        
class ImageTextDataset(Dataset):
    def __init__(self, data_path, class_file_path):
        df_class = pd.read_csv(class_file_path)
        class_dict = {}
        for _, row in df_class.iterrows():
            row = row.to_dict()
            image_id = row.pop('Image_id') 
            class_dict[image_id] = []
            for key in sorted(row):
            	class_dict[image_id].append(row[key])
            	
        self.classifier = class_dict
        
        self.data_files = [os.path.join(data_path,f) for f in os.listdir(data_path) if f.endswith('.pkl')]
        # Ensure the file exists before removing
        files_to_remove = [os.path.join(data_path, 'train_4677_a_1.pkl'), os.path.join(data_path, 'train_4677_a_2.pkl')]
 
        # Remove each file if it exists in the data_files list
        for file in files_to_remove:
            if file in self.data_files:
                self.data_files.remove(file)
                print(f"Removed {file} from data_files.")
            else:
                print(f"{file} not found in data_files.")
        print(f"Total Pickle Files Found: {len(self.data_files)}")
            
    def __len__(self) -> int:
        return len(self.data_files)
        
    def load_pickle(self, file_path):
        """Loads a single pickle file (one data point)."""
        with open(file_path, 'rb') as f:
            return pickle.load(f)
        
        
    def __getitem__(self, item: int) -> Tuple[torch.Tensor, ...]:
        file_path = self.data_files[item]
        entry = self.load_pickle(file_path)  # Load a single data point
        image_id, prefix, captions = entry
        image_id = image_id.split('.')[0]
        image_id = re.sub(r'_\d+$', '', image_id)
        #print(self.classifier['train_19990_a_2'])
        #class_out = self.classifier[image_id.split('.')[0]]
        class_out = self.classifier[image_id]
       
        prefix = np.concatenate((prefix, np.array(class_out)))
        
        return prefix, captions[0]
        
        

class MLP(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def __init__(self, sizes: Tuple[int, ...], bias=True, act=nn.Tanh):
        super(MLP, self).__init__()
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1], bias=bias))
            if i < len(sizes) - 2:
                layers.append(act())
        self.model = nn.Sequential(*layers)


class MlpTransformer(nn.Module):
    def __init__(self, in_dim, h_dim, out_d: Optional[int] = None, act=nnf.relu, dropout=0.):
        super().__init__()
        out_d = out_d if out_d is not None else in_dim
        self.fc1 = nn.Linear(in_dim, h_dim)
        self.act = act
        self.fc2 = nn.Linear(h_dim, out_d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class MultiHeadAttention(nn.Module):

    def __init__(self, dim_self, dim_ref, num_heads, bias=True, dropout=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim_self // num_heads
        self.scale = head_dim ** -0.5
        self.to_queries = nn.Linear(dim_self, dim_self, bias=bias)
        self.to_keys_values = nn.Linear(dim_ref, dim_self * 2, bias=bias)
        self.project = nn.Linear(dim_self, dim_self)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, y=None, mask=None):
        y = y if y is not None else x
        b, n, c = x.shape
        _, m, d = y.shape
        # b n h dh
        queries = self.to_queries(x).reshape(b, n, self.num_heads, c // self.num_heads)
        # b m 2 h dh
        keys_values = self.to_keys_values(y).reshape(b, m, 2, self.num_heads, c // self.num_heads)
        keys, values = keys_values[:, :, 0], keys_values[:, :, 1]
        attention = torch.einsum('bnhd,bmhd->bnmh', queries, keys) * self.scale
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1)
            attention = attention.masked_fill(mask.unsqueeze(3), float("-inf"))
        attention = attention.softmax(dim=2)
        out = torch.einsum('bnmh,bmhd->bnhd', attention, values).reshape(b, n, c)
        out = self.project(out)
        return out, attention


class TransformerLayer(nn.Module):

    def forward_with_attention(self, x, y=None, mask=None):
        x_, attention = self.attn(self.norm1(x), y, mask)
        x = x + x_
        x = x + self.mlp(self.norm2(x))
        return x, attention

    def forward(self, x, y=None, mask=None):
        x = x + self.attn(self.norm1(x), y, mask)[0]
        x = x + self.mlp(self.norm2(x))
        return x

    def __init__(self, dim_self, dim_ref, num_heads, mlp_ratio=4., bias=False, dropout=0., act=nnf.relu,
                 norm_layer: nn.Module = nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim_self)
        self.attn = MultiHeadAttention(dim_self, dim_ref, num_heads, bias=bias, dropout=dropout)
        self.norm2 = norm_layer(dim_self)
        self.mlp = MlpTransformer(dim_self, int(dim_self * mlp_ratio), act=act, dropout=dropout)


class Transformer(nn.Module):

    def forward_with_attention(self, x, y=None, mask=None):
        attentions = []
        for layer in self.layers:
            x, att = layer.forward_with_attention(x, y, mask)
            attentions.append(att)
        return x, attentions

    def forward(self, x, y=None, mask=None):
        for i, layer in enumerate(self.layers):
            if i % 2 == 0 and self.enc_dec: # cross
                x = layer(x, y)
            elif self.enc_dec:  # self
                x = layer(x, x, mask)
            else:  # self or cross
                x = layer(x, y, mask)
        return x

    def __init__(self, dim_self: int, num_heads: int, num_layers: int, dim_ref: Optional[int] = None,
                 mlp_ratio: float = 2., act=nnf.relu, norm_layer: nn.Module = nn.LayerNorm, enc_dec: bool = False):
        super(Transformer, self).__init__()
        dim_ref = dim_ref if dim_ref is not None else dim_self
        self.enc_dec = enc_dec
        if enc_dec:
            num_layers = num_layers * 2
        layers = []
        for i in range(num_layers):
            if i % 2 == 0 and enc_dec:  # cross
                layers.append(TransformerLayer(dim_self, dim_ref, num_heads, mlp_ratio, act=act, norm_layer=norm_layer))
            elif enc_dec:  # self
                layers.append(TransformerLayer(dim_self, dim_self, num_heads, mlp_ratio, act=act, norm_layer=norm_layer))
            else:  # self or cross
                layers.append(TransformerLayer(dim_self, dim_ref, num_heads, mlp_ratio, act=act, norm_layer=norm_layer))
        self.layers = nn.ModuleList(layers)

class TransformerMapper(nn.Module):
    def __init__(self, dim_clip: int, dim_embedding: int, prefix_length: int, clip_length: int, num_layers: int = 8):
        super(TransformerMapper, self).__init__()
        self.clip_length = clip_length
        self.transformer = Transformer(dim_embedding, 8, num_layers)
        self.linear = nn.Linear(dim_clip, clip_length * dim_embedding)
        self.prefix_const = nn.Parameter(torch.randn(prefix_length, dim_embedding), requires_grad=True)
        
    def forward(self, x):
        #print(x.shape)
        x = self.linear(x).view(x.shape[0], self.clip_length, -1)
        #print(x.shape)
        #print(self.prefix_const.unsqueeze(0).shape)
        #print(self.prefix_const.shape)
        prefix = self.prefix_const.unsqueeze(0).expand(x.shape[0], *self.prefix_const.shape)
        #print(prefix.shape)
        prefix = torch.cat((x, prefix), dim=1)
        out = self.transformer(prefix)[:, self.clip_length:]
        return out


class ClipCaptionModel(nn.Module):
    def __init__(self, clip_length: Optional[int]=None, prefix_size: int = 512, num_layers: int = 8, mapping_type = 'transformer'):
        super(ClipCaptionModel, self).__init__()
        self.llama = AutoModelForCausalLM.from_pretrained(MODEL_ID)
        self.hidden_size  = self.llama.config.hidden_size
        self.clip_project = TransformerMapper(prefix_size, self.hidden_size , PREFIX_LENGTH, clip_length, num_layers)
        
    def forward(self, tokens: torch.Tensor, prefix: torch.Tensor, mask: Optional[torch.Tensor] = None, labels: Optional[torch.Tensor] = None):
        embedding_text = self.llama.model.embed_tokens(tokens)
        prefix_projections = self.clip_project(prefix).view(-1, PREFIX_LENGTH, self.hidden_size)
        #print(prefix_projections.shape)
        embedding_cat = torch.cat((prefix_projections, embedding_text), dim=1)
        out = self.llama(inputs_embeds=embedding_cat, labels=labels, attention_mask=mask)
        return out
        
        
class ClipCaptionPrefix(ClipCaptionModel):

    def parameters(self, recurse: bool = True):
        return self.clip_project.parameters()

    def train(self, mode: bool = True):
        super(ClipCaptionPrefix, self).train(mode)
        self.llama.eval()
        return self



def train(dataset, model: ClipCaptionModel, lr: float = 2e-5, warmup_steps: int = 5000, output_dir: str = "."):

    device = torch.device('cuda:0')
    batch_size = 10
    epochs = 10
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    model = model.to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=lr)
    train_dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=collate_fn, num_workers=12)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=epochs * len(train_dataloader)
    )
    # save_config(args)
    for epoch in range(epochs):
        print(f">>> Training epoch {epoch}")
        #sys.stdout.flush()
        progress = tqdm(total=len(train_dataloader))
        for idx, (prefix, tokens, mask) in enumerate(train_dataloader):
            model.zero_grad()
            tokens, mask, prefix = tokens.to(device), mask.to(device), prefix.to(device, dtype=torch.float32)
            outputs = model(tokens, prefix, mask)
            logits = outputs.logits[:, PREFIX_LENGTH - 1: -1]
            loss = nnf.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens.flatten(), ignore_index=0)
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            progress.set_postfix({"loss": loss.item()})
            progress.update()
            if (idx + 1) % 10000 == 0:
                torch.save(
                    model.state_dict(),
                    os.path.join(output_dir, f"latest.pt"),
                )
        progress.close()
        if epoch % 2 == 0 or epoch == epochs - 1:
            torch.save(
                model.state_dict(),
                os.path.join(output_dir, f"{epoch:03d}.pt"),
            )
    return model
        
                                
def count_trainable_parameters(model):
    for p in model.parameters():
        if p.requires_grad:
            print(p)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)  
    
'''    
def print_trainable_parameters(model):
    total_params = 0
    print("Trainable Parameters:\n" + "-"*40)
    for name, param in model.named_parameters():
        if param.requires_grad:
            if not name.startswith('llama'):
                print(f"{name:<40} {list(param.shape)} \t=> {param.numel()} params")
                total_params += param.numel()
    print("-"*40)
    print(f"Total Trainable Parameters: {total_params:,}")                        
'''


def print_trainable_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def fmt(n):
        if n >= 1e9:
            return f"{n/1e9:.2f}B"
        elif n >= 1e6:
            return f"{n/1e6:.2f}M"
        else:
            return str(n)

    print(f"Total Parameters: {fmt(total_params)}")
    print(f"Trainable Parameters: {fmt(trainable_params)}")
                       
                        
                        
                        
                        
                        
def main():
    #prefix_dim = 768
    prefix_dim = 512 + 18
    clip_length = 10 
    num_layers = 8
    mapping_type = 'transformer'
    #data_path = '/data2/.../cache-train-blip-base.pkl'
    #data_path = '/data2/.../train_impression.pkl'
    data_path = '/data/.../train_impression_id/'
    #model_path = '../output_llama_ctrate_report/004.pt'
    model = ClipCaptionPrefix(clip_length, prefix_dim, num_layers, mapping_type)
    #model.load_state_dict(torch.load(model_path, map_location=device))
    class_file_path = './ctrate_train_logits.csv'
    print("Train only prefix")
    print("Trainable parameters:", count_trainable_parameters(model))
    print_trainable_parameters(model)
    dataset = ImageTextDataset(data_path, class_file_path)
    train(dataset, model, output_dir='./output_llama_mapper_ctrate_scratch_freeze/')

    
    
if __name__ == '__main__':
    main()
                   
               
Displaying train_llama_mapper.py.
