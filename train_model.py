import math
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np 
import os 
import pandas as pd
import pickle 
import random   
import torch
import torch.nn as nn 

from TIDe_AL.model import *   
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR  
from torch.utils.data import Sampler, TensorDataset, DataLoader, Dataset    

# Setup CUDA device dynamically
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache()       

print(DEVICE)    

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) 
PROJECT_ROOT = SCRIPT_DIR  

#save results into current run
results_folder_path = os.path.join(PROJECT_ROOT, "results", "results_run_5")
#load model from previous run 
results_folder_load_model_path = os.path.join(PROJECT_ROOT, "results", "results_run_4")      

os.makedirs(results_folder_path, exist_ok=True)  

class SizeBucketBatchSampler(Sampler):

    def __init__(self, dataset, batch_size, shuffle=True, topology = None): 
            self.dataset = dataset 
            self.batch_size = batch_size
            self.shuffle = shuffle  
            self.topology = topology      

            # 1. Group dataset indices by node count (N)
            self.buckets = {}
            for idx, sample in enumerate(dataset.samples):
                # Assuming dataset[idx] returns (data_tensor, target_matrix)
                # data_tensor shape: (n_time_series, steps, num_genes)
 
                num_genes = sample[1].shape[-1] 

                if self.topology is not None:
                    sample_topology = sample[3]
                    
                    if self.topology != sample_topology:
                        continue  
                
                if num_genes not in self.buckets:
                    self.buckets[num_genes] = []

                self.buckets[num_genes].append(idx)  

    def __iter__(self):   
        batches = []  

        # 2. Chunk indices within each size bucket
        for num_genes, indices in self.buckets.items():
            indices_copy = list(indices)
            if self.shuffle:
                random.shuffle(indices_copy)  
            
            for i in range(0, len(indices_copy), self.batch_size):
                batches.append(indices_copy[i:i + self.batch_size]) 
        
        # 3. Interleave/shuffle the batch order across buckets
        if self.shuffle:
            random.shuffle(batches)
            
        for batch in batches:
            yield batch    

    def __len__(self):
            total_batches = 0
            for indices in self.buckets.values():
                total_batches += (len(indices) + self.batch_size - 1) // self.batch_size
            return total_batches                  

class GRNDataset(Dataset):
    def __init__(self, folder_names, network_names, network_ids_list, grn_sizes, steps=48, data_folder="data_star"):         
        super().__init__()
        self.samples = []  # Stores tuples of: (time_series_tensor, adj_matrix_tensor)  

        for folder_name, grn_size, network_name, network_ids in zip(folder_names, grn_sizes, network_names, network_ids_list):
            network_folder = os.path.join(PROJECT_ROOT, data_folder, f"{folder_name}_{grn_size}")    

            for net_id in network_ids:
                network_folder_path = os.path.join(PROJECT_ROOT, data_folder, f"{folder_name}_{grn_size}") 
                time_series_path = os.path.join(network_folder_path, f"{network_name}-{net_id}_dream4_timeseries.tsv") 
                network_structure_path = os.path.join(network_folder_path,f"{network_name}-{net_id}_goldstandard_signed.tsv")
                connections_df = pd.read_csv(network_structure_path, sep="\t", header=None)    
                df_time_series_combined = readTimeSeriesFile(time_series_path)  

                adj_truth = getADJ(connections_df,  df_time_series_combined.columns[1:])       

                topology = get_topology(adj_truth)  

                df_time_series = df_time_series_combined[df_time_series_combined.columns[1:]]  
                npy_time_series = df_time_series.to_numpy(dtype="f") 

                rows, cols = npy_time_series.shape 
                n_time_series = (int)(rows/steps)  

                print(folder_name + "_" + str(net_id))    

                npy_time_series = npy_time_series.reshape(n_time_series, steps, grn_size)  
                full_data_time_series_tensor = torch.from_numpy(npy_time_series) 

                unique_net_id = f"{folder_name}-{network_name}-{grn_size}-{net_id}"  

                # Store all trajectory samples paired with its target matrix
                self.samples.append((full_data_time_series_tensor, adj_truth, unique_net_id, topology))       

                # Store each individual trajectory sample paired with its target matrix
                #for sample_idx in range(n_time_series):
                #   self.samples.append((full_data_time_series_tensor[sample_idx], adj_truth, unique_net_id))     

        print(f"[Dataset] Successfully loaded {len(self.samples)} trajectory samples into RAM.")    

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Zero disk read - returns pre-computed GPU-ready tensors instantly
        return self.samples[idx] 

def get_topology(adj_matrix):

    topology = "non-star"   

    n = adj_matrix.shape[0] 

    row_sum = torch.sum(adj_matrix, dim=1) 

    if (row_sum > 0).sum() == 1:
        if row_sum.sum() > 0.9*(n-1): 
            topology = "star"   

    return topology    


def print_losses(super_epoch, epoch, loss_value):
    if (epoch % 10 == 0):
        print(f"Epoch {super_epoch}:{epoch}")  
        print("Total loss: " + str(loss_value))         

def readTimeSeriesFile(filePath):
    df_data = pd.read_csv(filePath, sep="\t", decimal=",")  
    df_data = df_data.apply(pd.to_numeric) 
    df_data = df_data.dropna()
    return df_data 

def getADJ(connections_df, columns): 
    adj = np.zeros((len(columns), len(columns))) 

    for _, row in connections_df.iterrows():
        source = row.iloc[0]
        target = row.iloc[1]
        sign = row.iloc[2]
        if sign == "+" or sign == "-":
            source_ind = columns.get_loc(source)
            trg_ind = columns.get_loc(target)   
            adj[source_ind, trg_ind] = 1


    return torch.from_numpy(adj).float()    


def custom_bce_loss(probs: torch.Tensor, targets: torch.Tensor, w_pos: float = 1, eps: float = 1e-7) -> torch.Tensor:
    """
    Computes Binary Cross Entropy from probabilities.  
    
    probs: Predicted probabilities in range [0, 1]
    targets: Ground truth binary labels (0 or 1)
    eps: Small value to prevent log(0) instabilities
    """
    # Clamp probabilities to safe range [eps, 1 - eps]
    probs_clamped = torch.clamp(probs, min=eps, max=1.0 - eps) 
    
    # Calculate element-wise loss
    loss = -(w_pos*targets * torch.log(probs_clamped) + (1.0 - targets) * torch.log(1.0 - probs_clamped))
    
    # Take mean over the batch
    return torch.mean(loss)     

def getCounts(adjacency_matrix):
    n_ones = (adjacency_matrix == 1).sum().item() 
    n_zeros = (adjacency_matrix == 0).sum().item()  

    return n_ones, n_zeros

def getLossWeigths(adjacency_matrices, gamma = 0.75, eps = 1e-8): 
    n_ones_total = 0
    n_zeros_total = 0  

    for adj in adjacency_matrices:
        n_ones, n_zeros = getCounts(adj) 
        n_ones_total = n_ones_total + n_ones
        n_zeros_total = n_zeros_total + n_zeros

    ratio = n_zeros_total/(n_ones_total + eps)    
    w_pos =  ratio**gamma                 

    return w_pos           

def main():    

    out_str = ""
    features_per_gene = 64                                           
    steps = 48     
    batch_size = 64                         
    n_epochs = 1000              
    load_model = True       


    folders = ["Bacillus_subtilis_subnetworks", "Bacillus_subtilis_subnetworks", "Bacillus_subtilis_subnetworks",
               "E_coli_subnetworks", "E_coli_subnetworks", "E_coli_subnetworks",
               "Yeast_subnetworks", "Yeast_subnetworks", "Yeast_subnetworks", 
               "Mycobacterium_tuberculosis_subnetworks", "Mycobacterium_tuberculosis_subnetworks", "Mycobacterium_tuberculosis_subnetworks"]              

    network_names=["Bacillus_subtilis", "Bacillus_subtilis",  "Bacillus_subtilis",     
                "Ecoli", "Ecoli", "Ecoli", 
                "Yeast", "Yeast", "Yeast",
                "Mycobacterium_tuberculosis", "Mycobacterium_tuberculosis", "Mycobacterium_tuberculosis"]                      
               
    grn_sizes = [32, 64, 128,
                 32, 64, 128,
                 32, 64, 128,
                 32, 64, 128]    
           
    network_ids_list = [list(range(1, 126)), list(range(1, 501)), list(range(1, 2001)), 
                        list(range(1, 126)), list(range(1, 501)), list(range(1, 2001)),
                        list(range(1, 126)), list(range(1, 501)), list(range(1, 2001)),
                        list(range(1, 126)), list(range(1, 501)), list(range(1, 2001))]          
    
    train_dataset = GRNDataset(     
        folder_names=folders, 
        network_names=network_names,
        network_ids_list=network_ids_list,   
        grn_sizes=grn_sizes, 
        steps=steps,
        data_folder="data_no_star"
    )         

    folders = ["Bacillus_subtilis_subnetworks", "Bacillus_subtilis_subnetworks", "Bacillus_subtilis_subnetworks", "Bacillus_subtilis_subnetworks",
               "E_coli_subnetworks", "E_coli_subnetworks", "E_coli_subnetworks", "E_coli_subnetworks",
               "Yeast_subnetworks", "Yeast_subnetworks", "Yeast_subnetworks", "Yeast_subnetworks", 
               "Mycobacterium_tuberculosis_subnetworks", "Mycobacterium_tuberculosis_subnetworks", "Mycobacterium_tuberculosis_subnetworks", "Mycobacterium_tuberculosis_subnetworks"]                 

    network_names=["Bacillus_subtilis", "Bacillus_subtilis", "Bacillus_subtilis", "Bacillus_subtilis",     
                "Ecoli", "Ecoli", "Ecoli", "Ecoli",
                "Yeast", "Yeast", "Yeast", "Yeast",
                "Mycobacterium_tuberculosis", "Mycobacterium_tuberculosis", "Mycobacterium_tuberculosis", "Mycobacterium_tuberculosis"]        

    grn_sizes = [16, 32, 64, 128,
                 16, 32, 64, 128,
                 16, 32, 64, 128,
                 16, 32, 64, 128]                 

    validation_dataset = GRNDataset(
        folder_names=folders, 
        network_names=network_names,  
        network_ids_list=[list(range(126, 131)), list(range(501, 506)), list(range(2001, 2006)), list(range(8001, 8006)), 
                          list(range(126, 131)), list(range(501, 506)), list(range(2001, 2006)), list(range(8001, 8006)),
                          list(range(126, 131)), list(range(501, 506)), list(range(2001, 2006)), list(range(8001, 8006)),
                          list(range(126, 131)), list(range(501, 506)), list(range(2001, 2006)), list(range(8001, 8006))],                                 
        grn_sizes=grn_sizes,        
        steps=steps,
        data_folder="data_star"                
    )                     

    bucket_sampler = SizeBucketBatchSampler(train_dataset, batch_size=batch_size, shuffle=True) #use topology="non-star" for non-star topology only         

    num_samples = sum(len(indices) for indices in bucket_sampler.buckets.values())
    print(f"Number of non-star training samples: {num_samples}")    
    out_str = out_str + f"Number of non-star training samples: {num_samples}"   

    train_loader = DataLoader(
            train_dataset, 
            batch_sampler=bucket_sampler
    )            

    encoder_model = TIDeAL(features_per_gene) 
    if load_model:
        state_dict = torch.load(os.path.join(results_folder_load_model_path, "model_state.pkl"), weights_only=True)   
        encoder_model.load_state_dict(state_dict)  
    encoder_model.to(DEVICE)     

    optimizer = torch.optim.AdamW(encoder_model.parameters(), lr=0.001, weight_decay=0.0001, betas=(0.5, 0.99))          

    scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)     

    #criterion = nn.BCELoss()                

    print("\n--- Starting Training ---")  
    out_str = out_str + "\n--- Starting Training ---"
    encoder_model.train()

    all_adj = [sample[1] for sample in train_dataset.samples]    
    wpos_global = getLossWeigths(all_adj)     
            
    for epoch in range(n_epochs): 
        epoch_loss = 0.0 

        for batch_ts, adj_truth, _, _ in train_loader: 

            batch_ts = batch_ts.to(DEVICE)
            adj_truth = adj_truth.to(DEVICE)  

            optimizer.zero_grad()
            A, adj_list = encoder_model(batch_ts)  

            wpos_local = getLossWeigths([adj_truth])         

            loss = custom_bce_loss(A, adj_truth, w_pos=0.5*wpos_local + 0.5*wpos_global) 

            loss.backward()       
            optimizer.step()   

            epoch_loss = epoch_loss + loss.item()

        scheduler.step()   

        if epoch % 2 == 0:
            avg_loss = epoch_loss / len(train_loader) 
            current_lr = scheduler.get_last_lr()[0] 
            print(f"Epoch {epoch:06d} | Average Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")  
            out_str = out_str + "\n" + f"Epoch {epoch:06d} | Average Loss: {avg_loss:.4f} | LR: {current_lr:.6f}"         


    print("\n--- Validating on unseen Networks ---") 
    out_str = out_str + "\n--- Validating on unseen Networks ---"       

    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False) 

    with torch.no_grad():  
        network_predictions = {}  

        #iterate over all validation samples and group predictions 
        for batch_ts, adj_truth, net_id_tuple, topology in validation_loader:  

            batch_ts = batch_ts.to(DEVICE) 
            adj_truth = adj_truth.to(DEVICE)

            net_id = net_id_tuple[0]          

            A_pred, _ = encoder_model(batch_ts)   
 
            A_pred = A_pred.cpu().numpy()                       

            threshold = 0.5 #np.quantile(mean_pred, 0.90)   
            A_pred[A_pred >= threshold] = 1     
            A_pred[A_pred < threshold] = 0    

            network_predictions[net_id] = {"Pred": A_pred, "True":adj_truth}        

            y_true = adj_truth.cpu().numpy().astype(int).flatten()  
            y_pred = A_pred.astype(int).flatten()         

            print(f"Metrics for {net_id} with {topology} topology")
            out_str = out_str + f"Metrics for {net_id} with {topology} topology"    
            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0) 
            f1 = f1_score(y_true, y_pred, zero_division=0) 

            print(f"Accuracy:  {accuracy:.4f}")
            out_str = out_str + f"\n Accuracy:  {accuracy:.4f}" 
            print(f"Precision: {precision:.4f}")
            out_str = out_str + f"\n Precision: {precision:.4f}"
            print(f"Recall:    {recall:.4f}")
            out_str = out_str + f"\n Recall:    {recall:.4f}"  
            print(f"F1 Score:  {f1:.4f}") 
            out_str = out_str + f"\n F1 Score:  {f1:.4f}"       

    #save experiments data 
    print("\n--- Pickling experiment model and results ---") 

    cpu_state_dict = {k: v.cpu() for k, v in encoder_model.state_dict().items()} 
    with open(os.path.join(results_folder_path, "model_state.pkl"), "wb") as f:
            torch.save(cpu_state_dict, f)
    print(f"Model weights successfully pickled")  

    with open(os.path.join(results_folder_path, "predictions_ground_truth.pkl"), "wb") as f:
        torch.save(network_predictions, f)   
    print(f"Model predictions and ground truths successfully pickled")    

    with open(os.path.join(results_folder_path, "output.txt"), "w", encoding="utf-8") as f:
        f.write(out_str) 


if __name__ == "__main__":  
    np.set_printoptions(linewidth=np.inf, threshold=np.inf, precision=2, suppress=True)  
    torch.set_printoptions(linewidth=10000, threshold=10000, precision=2, sci_mode=False)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)  

    main()               



