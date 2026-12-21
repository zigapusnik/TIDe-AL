import math
import numpy as np 
import pandas as pd
import pingouin as pg
import os  
import random  
import torch
import torch.nn as nn

from sklearn.covariance import GraphicalLasso 
from sklearn.linear_model import Lasso 
from sklearn.linear_model import LassoCV 
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from statsmodels.tsa.ar_model import AutoReg 
from statsmodels.tsa.stattools import grangercausalitytests 


class EnsembleLayer(nn.Module): 
    def __init__(self, n_matrices=4): 
        super().__init__() 
        self.thetas =  nn.Parameter(torch.zeros(n_matrices))  
        self.activation = nn.Softmax(dim=0)      

    def forward(self, A_grouped, matrices): 
        B, N, _ = A_grouped.shape
        pooled_matrices = []
        for A in matrices:
            A = A.reshape(B, -1, N, N) 
            A = A.mean(dim=1) 
            pooled_matrices.append(A)  

        all_matrices = [A_grouped] + pooled_matrices
        all_matrices = torch.stack(all_matrices, dim=0)

        weights = self.activation(self.thetas)    
        weights = weights.view(-1, 1, 1, 1)         

        A_final = (weights * all_matrices).sum(dim=0)                

        return A_final  

class AttentionPooling(nn.Module):
    def __init__(self, embed_dim, num_heads=1, batch_first=True): 
        super().__init__()
        # Single learnable query vector of fixed size embed_dim
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim)) 
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=batch_first)  

    def forward(self, x):  
        # x shape: (Batch, T, F)
        B = x.shape[0]
        
        # Expand query for batch: (Batch, 1, F)
        q = self.query.expand(B, -1, -1) 
        
        # Q=(B, 1, F), K=(B, T, F), V=(B, T, F)
        # Attended output shape: (Batch, 1, F)
        pooled, _ = self.attn(query=q, key=x, value=x)
        
        # Collapse the 1-dimension -> Output: (Batch, F)
        return pooled.squeeze(1)    

class MLPEdgeEvaluator(nn.Module):

    def __init__(self, features_per_gene, use_bias=True):
        super().__init__()

        self.mlp = nn.Sequential( 
            nn.Linear(2*features_per_gene, 2*features_per_gene),
            nn.GELU(),
            nn.Linear(2*features_per_gene, 1) 
        )  

        self.activation = nn.Sigmoid()

        self.use_bias = use_bias 

        if self.use_bias:
            self.b = nn.Parameter(torch.zeros(1)) 

    def forward(self, G):
        # G: [B, N, F]
        B, N, F = G.shape  

        # Source features: [B, N, 1, F] -> [B, N, N, F]
        src = G.unsqueeze(2).expand(-1, -1, N, -1) 

        # Target features: [B, 1, N, F] -> [B, N, N, F]
        trg = G.unsqueeze(1).expand(-1, N, -1, -1)

        # Pair representation: [B, N, N, 2F]
        pair = torch.cat([src, trg], dim=-1)

        # Score each pair
        out = self.mlp(pair).squeeze(-1)   # [B, N, N]    

        if self.use_bias:
            out = out + self.b 

        return self.activation(out)  

    
class EdgeEvaluator(nn.Module):

    def __init__(self, features_per_gene, use_bias = False):
        super().__init__() 
        self.W_proj_src = nn.Linear(features_per_gene, features_per_gene, bias=False) 
        self.W_proj_trg = nn.Linear(features_per_gene, features_per_gene, bias=False)
        self.use_bias=use_bias
        self.activation_projection = nn.GELU()           

        self.activation = nn.Sigmoid()  

        if self.use_bias:
            self.b = nn.Parameter(torch.zeros(1))                


    def forward(self, G):
        #billinear weight computation for edge evaluation
        G_proj_src = self.activation_projection(self.W_proj_src(G))     
        G_proj_trg = self.activation_projection(self.W_proj_trg(G))         

        d = G_proj_src.shape[-1] 
        out = torch.bmm(G_proj_src, G_proj_trg.transpose(-2, -1)) / math.sqrt(d)    

        if self.use_bias: 
            out = out + self.b  

        return self.activation(out)             
    
class TIDeAL(nn.Module):   
    def __init__(self, features_per_gene):  
        super().__init__()  
        self.features_per_gene = features_per_gene 

        self.lstm_encoder = nn.LSTM(1, features_per_gene, num_layers=1, batch_first = True)      

        self.ffn_lstm = nn.Sequential(
            nn.Linear(4*features_per_gene + 2*self.features_per_gene, features_per_gene)
            )           

        self.norm_genes_lstm = nn.LayerNorm(features_per_gene) # Stabilizer     

        self.edge_evaluator_1 = MLPEdgeEvaluator(features_per_gene, use_bias=True)          

        ################Attention layer 2################## 
        self.attn_genes1 = nn.MultiheadAttention(embed_dim=features_per_gene, num_heads=2, batch_first=True)          
        self.norm_genes1 = nn.LayerNorm(features_per_gene) # Stabilizer   

        self.ffn_genes1 = nn.Sequential( 
            nn.Linear(features_per_gene, 2*features_per_gene), 
            nn.GELU(),
            nn.Dropout(p=0.1), 
            nn.Linear(2*features_per_gene, features_per_gene) 
        )   

        self.norm_ffn1 = nn.LayerNorm(features_per_gene)   

        ################ Estimate adjacency 1###############  
        self.edge_evaluator_2 = MLPEdgeEvaluator(features_per_gene, use_bias=True)     

        ################Attention layer 2##################
        self.attn_genes2 = nn.MultiheadAttention(embed_dim=features_per_gene, num_heads=2, batch_first=True)          
        self.norm_genes2 = nn.LayerNorm(features_per_gene) # Stabilizer   

        self.ffn_genes2 = nn.Sequential( 
            nn.Linear(features_per_gene, 2*features_per_gene), 
            nn.GELU(),
            nn.Dropout(p=0.1), 
            nn.Linear(2*features_per_gene, features_per_gene) 
        )  

        self.norm_ffn2 = nn.LayerNorm(features_per_gene)
        ################ Estimate adjacency 1###############               
        self.edge_evaluator_3 = MLPEdgeEvaluator(features_per_gene, use_bias=True)    

        ################Attention layer 3##################
        self.attn_genes3 = nn.MultiheadAttention(embed_dim=features_per_gene, num_heads=2, batch_first=True)          
        self.norm_genes3 = nn.LayerNorm(features_per_gene) # Stabilizer   

        self.ffn_genes3 = nn.Sequential( 
            nn.Linear(features_per_gene, 2*features_per_gene), 
            nn.GELU(),
            nn.Dropout(p=0.1), 
            nn.Linear(2*features_per_gene, features_per_gene) 
        )  

        self.norm_ffn3 = nn.LayerNorm(features_per_gene)      

        #cross time series attention   

        self.attn_series = AttentionPooling(embed_dim=features_per_gene, num_heads=2, batch_first=True)              
        self.norm_series_att = nn.LayerNorm(features_per_gene)  

        self.ffn_series = nn.Sequential(
            nn.Linear(features_per_gene, 2*features_per_gene),
            nn.GELU(),
            nn.Dropout(p=0.1),   
            nn.Linear(2*features_per_gene, features_per_gene) 
        )         

        self.norm_series = nn.LayerNorm(features_per_gene)    
        
         
        self.edge_evaluator_final = MLPEdgeEvaluator(features_per_gene, use_bias=True)

        self.ensemble_predictor = EnsembleLayer() 
        #self.edge_evaluator = EdgeEvaluator(features_per_gene, use_bias=True)       
              
    def encode(self, data_tensor):    
        ############################################################################################################################            
        ####################################################encoder#################################################################
        ############################################################################################################################
        self.batch_size, self.n_time_series, self.steps, self.num_genes = data_tensor.shape   

        #Reshape inputs for LSTM 
        lstm_input = data_tensor.permute(0, 1, 3, 2).unsqueeze(-1)  
        lstm_input = lstm_input.reshape(self.batch_size * self.n_time_series * self.num_genes, self.steps, 1)  

        #Extract final hidden state (step 56) per gene 
        c1, _ = self.lstm_encoder(lstm_input)  

        T = c1.shape[1]                            

        #pool by time dimension  
        #flip c1
        c1_flipped = torch.flip(c1, dims=[1])   


        d1_mean = c1.mean(dim=1) 
        d1_min, min_indices = c1_flipped.min(dim=1)       
        d1_max, max_indices = c1_flipped.max(dim=1)  
        d1_last = c1[:,-1,:]     

        min_index = 1.0 - min_indices.float()/(T-1)         
        max_index = 1.0 - max_indices.float()/(T-1)            

        d1 = torch.cat([d1_mean, d1_min, d1_max, d1_last, min_index, max_index], dim=-1)                   

        d1 = d1.reshape(self.batch_size*self.n_time_series,  self.num_genes, 4*self.features_per_gene + 2*self.features_per_gene)        

        #feed forward after lstm     
        d1_reduced = self.ffn_lstm(d1) 
        d1_reduced = self.norm_genes_lstm(d1_reduced)

        A1 = self.edge_evaluator_1(d1_reduced)
        attn_bias1 = torch.log(A1 + 1e-8) 
        attn_bias1 = attn_bias1.repeat_interleave(self.attn_genes1.num_heads, dim=0)                

        g_attn1, _ = self.attn_genes1(d1_reduced, d1_reduced, d1_reduced, attn_mask = attn_bias1)   
        h1 = self.norm_genes1(d1_reduced + g_attn1)    
        ff1_out = self.ffn_genes1(h1)  
        h1 = self.norm_ffn1(ff1_out + h1)     

        A2 = self.edge_evaluator_2(h1) 
        attn_bias2 = torch.log(A2 + 1e-8)
        attn_bias2 = attn_bias2.repeat_interleave(self.attn_genes2.num_heads, dim=0)                  

        g_attn2, _ = self.attn_genes2(h1, h1, h1, attn_mask = attn_bias2)   
        h2 = self.norm_genes2(h1 + g_attn2)    
        ff2_out = self.ffn_genes2(h2) 
        h2 = self.norm_ffn2(ff2_out + h2)   

        A3 = self.edge_evaluator_3(h2)  
        attn_bias3 = torch.log(A3 + 1e-8)       
        attn_bias3 = attn_bias3.repeat_interleave(self.attn_genes3.num_heads, dim=0)                             

        g_attn3, _ = self.attn_genes3(h2, h2, h2, attn_mask = attn_bias3)   
        h3 = self.norm_genes3(h2 + g_attn3)     
        ff3_out = self.ffn_genes3(h3)  
        h3 = self.norm_ffn3(ff3_out + h3)                   


        h3 = h3.reshape(self.batch_size, self.n_time_series,  self.num_genes, self.features_per_gene)    
        h3 = h3.permute(0, 2, 1, 3)
        h3 = h3.reshape(self.batch_size*self.num_genes, self.n_time_series, self.features_per_gene)         

        g_attn_series = self.attn_series(h3)      
        g_attn_series = g_attn_series.reshape(self.batch_size, self.num_genes, self.features_per_gene)
        g_attn_series = self.norm_series_att(g_attn_series)             
                 
        ff2_series_out = self.ffn_series(g_attn_series)   
        out = self.norm_series(ff2_series_out + g_attn_series)            

        return out, [A1, A2, A3]                       

    def forward(self, batch_tensor):
        d1, adj_list = self.encode(batch_tensor) 
        A_grouped = self.edge_evaluator_final(d1)   

        A_final = self.ensemble_predictor(A_grouped, adj_list) 

        return A_final, adj_list  




        