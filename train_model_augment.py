import csv
import math
import numpy as np
import os
import pandas as pd
import random
import torch

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Sampler, DataLoader, Dataset

from TIDe_AL.model import TIDeAL


# Setup CUDA device dynamically
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = SCRIPT_DIR

# Save results into current run and load the model from the previous run
results_folder_path = os.path.join(PROJECT_ROOT, "results", "results_run_5")
results_folder_load_model_path = os.path.join(PROJECT_ROOT, "results", "results_run_4")

# Run 5 data augmentation
MIN_STEPS = 12
MIN_SERIES = 1 
MAX_SERIES = 10 
NOISE_STD = 0.0

# Relative probability of selecting each augmentation for a batch
# full ... retain all time series experiments and time points   
#subset ... select smaller number of time series experiments from 1 to 9
#crop ... select number of time series experiments from 1 to 10 and and randomly select temporal window
#subsample ... select number of time series experiments from 1 to 10 and select fewer approximately evenly spaced timepoints across experimental duration
#crop_subsample ... select number of time series experiments from 1 to 10 and randomly select temporal window and  select fewer approximately evenly spaced timepoints wthin temporal window  
MODES = {"full": 0.2, "subset": 0.2, "crop": 0.2, "subsample": 0.2, "crop_subsample": 0.2}    

# Original validation networks
VALIDATE = True
VALID_LIST = {16: list(range(126, 131)), 32: list(range(501, 506)), 64: list(range(2001, 2006)), 128: list(range(8001, 8006))} 

class AugmentedBucketBatchSampler(Sampler):

    def __init__(self, dataset, batch_size, shuffle=True):

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Group original networks with the same dimensions before augmentation
        self.buckets = {}  

        for idx, sample in enumerate(dataset.samples):
            num_genes = sample[0].shape[-1] 
            if num_genes not in self.buckets:
                self.buckets[num_genes] = []

            self.buckets[num_genes].append(idx)  


    def __iter__(self):
        batches = []  
        rng = random.Random()  

        # Iterate over buckets 
        for num_genes, indices in self.buckets.items():
            indices_copy = list(indices)
            if self.shuffle:
                random.shuffle(indices_copy)   



            for i in range(0, len(indices_copy), self.batch_size):

                batch_indices = indices_copy[i:i + self.batch_size] 
                sample = self.dataset.samples[batch_indices[0]]
                n_time_series, steps, _ = sample[0].shape   
                
                batch = [] 
                # Select augmentation mode and dimensions for the batch
                #select mode and dimensions for whole batch 
                mode, n_selected_series, n_selected_steps = getBatchShape(rng, n_time_series, steps)       
                for j in batch_indices:
                    sample_indices = getSampleIndices(rng, j, n_selected_series, n_selected_steps, n_time_series, steps, mode)
                    batch.append(sample_indices) 

                batches.append(batch)  
        
        # 3. Interleave/shuffle the batch order across buckets
        if self.shuffle:
            random.shuffle(batches)
            
        for batch in batches:
            yield batch    

    def __len__(self):
            total_batches = 0
            for indices in self.buckets.values():
                total_batches +=  math.ceil(len(indices) / self.batch_size)  
            return total_batches        


#subset ... select smaller number of time series experiments from 1 to 10
#crop ... select smaller number of time series experiments from 1 to 10 and randomly select temporal window
#subsample ... select fewer approximately evenly spaced timepoints across experimental duration and select smaller number of time series experiments from 1 to 10 
#crop_subsample ... select smaller number of time series experiments from 1 to 10 and randomly select temporal window and  select fewer approximately evenly spaced timepoints across experimental duration
def getBatchShape(rng, n_time_series, steps):
    max_series = n_time_series

    modes = [mode for mode in MODES if MODES[mode] > 0]

    weights = [MODES[mode] for mode in modes]
    mode = rng.choices(modes, weights=weights)[0]

    if mode == "full":
        return mode, max_series, steps
    if mode == "subset":
        return mode, rng.randint(MIN_SERIES, max_series - 1), steps 
    max_steps = steps - 1
    if mode == "subsample" or mode=="crop":
        return mode, rng.randint(MIN_SERIES, max_series), rng.randint(MIN_STEPS, max_steps)   
    # For crop_subsample we must remove at least two steps 
    max_steps = steps - 2

    #crop_subsample
    return mode, rng.randint(MIN_SERIES, max_series), rng.randint(MIN_STEPS, max_steps)    

# Relative probability of selecting each augmentation for a batch
# full ... retain all time series experiments and time points
#subset ... select smaller number of time series experiments from 1 to 9
#crop ... select number of time series experiments from 1 to 10 and and randomly select temporal window
#subsample ... select number of time series experiments from 1 to 10 and select fewer approximately evenly spaced timepoints across experimental duration
#crop_subsample ... select number of time series experiments from 1 to 10 and randomly select temporal window and  select fewer approximately evenly spaced timepoints wthin temporal window
def getSampleIndices(rng, indx, n_selected_series, n_selected_steps, n_time_series, steps, mode):

    #randomly select time series of a sample 
    series_indices = sorted(rng.sample(range(n_time_series), n_selected_series))

    window_size = steps
    if mode == "crop":
        window_size = n_selected_steps 
    elif mode == "crop_subsample":
        window_size = rng.randint(n_selected_steps + 1, steps - 1)   

    start = rng.randint(0, steps - window_size)
    end = start + window_size 

    # Use the same time points for all selected trajectories of this network
    if window_size == n_selected_steps: 
        time_indices = list(range(start, end))
    else:
        time_indices = np.linspace(start, end - 1, n_selected_steps).round().astype(int).tolist() 

    # Optional noise is sampled independently for each augmented network
    noise_seed = None
    if NOISE_STD > 0:
        noise_seed = rng.randrange(2**31) 

    return indx, series_indices, time_indices, mode, noise_seed  


class GRNDataset(Dataset):

    def __init__(self, folder_names, network_names, network_ids_list, grn_sizes, steps=48, data_folder="data_star"):

        super().__init__()
        self.samples = []
        self.steps = steps

        if not (len(folder_names) == len(network_names) == len(network_ids_list) == len(grn_sizes)):
            raise ValueError("Provide one folder, network name and list of IDs per network size.")

        for folder_name, grn_size, network_name, network_ids in zip(folder_names, grn_sizes, network_names, network_ids_list):

            for net_id in network_ids:
                network_folder_path = os.path.join(PROJECT_ROOT, data_folder, f"{folder_name}_{grn_size}")  
                time_series_path = os.path.join(network_folder_path, f"{network_name}-{net_id}_dream4_timeseries.tsv")
                network_structure_path = os.path.join(network_folder_path, f"{network_name}-{net_id}_goldstandard_signed.tsv") 

                df_time_series_combined = readTimeSeriesFile(time_series_path)
                connections_df = pd.read_csv(network_structure_path, sep="\t", header=None, dtype=str, keep_default_na=False)

                gene_columns = df_time_series_combined.columns[1:]
                rows = len(df_time_series_combined)

                n_time_series = (int)(rows/steps) 

                adj_truth = getADJ(connections_df, gene_columns) 

                npy_time_series = df_time_series_combined[gene_columns].to_numpy(dtype=np.float32)
                npy_time_series = npy_time_series.reshape(n_time_series, steps, grn_size)
                full_data_time_series_tensor = torch.from_numpy(np.ascontiguousarray(npy_time_series))

                unique_net_id = f"{folder_name}-{network_name}-{grn_size}-{net_id}" 

                # Store the original data once. Select the clip in __getitem__ during training.
                self.samples.append((full_data_time_series_tensor, adj_truth, unique_net_id))

            print(f"Loaded {len(network_ids)} networks from {folder_name}_{grn_size}", flush=True)

        print(f"[Dataset] Successfully loaded {len(self.samples)} networks into RAM.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        # Validation and test samples uses the complete time series
        if not isinstance(idx, tuple):
            return self.samples[idx]


        indx, series_indices, time_indices, mode, noise_seed = idx 
        full_data_time_series_tensor, adj_truth, unique_net_id = self.samples[indx]


        time_series_tensor = full_data_time_series_tensor[series_indices, :, :]
        time_series_tensor = time_series_tensor[:, time_indices, :] 

        if NOISE_STD > 0:
            generator = torch.Generator().manual_seed(noise_seed)
            noise = torch.randn(time_series_tensor.shape, generator=generator)
            time_series_tensor = torch.clamp(time_series_tensor + NOISE_STD * noise, 0, 1) 

        return time_series_tensor, adj_truth, unique_net_id  

def readTimeSeriesFile(filePath):

    # Accept both decimal commas and decimal points. Skip only empty lines between trajectories.
    with open(filePath, "r", encoding="utf-8-sig") as file:
        columns = next(csv.reader(file, delimiter="\t"), [])
        columns = [column.strip() for column in columns]

        if not columns or columns[0].lower() != "time" or len(set(columns)) != len(columns):
            raise ValueError(f"{filePath}: expected Time followed by unique gene IDs.")

        columns[0] = "Time"
        rows = (line.replace(",", ".") for line in file if line.strip())
        try:
            values = np.loadtxt(rows, delimiter="\t", comments=None, ndmin=2)
        except ValueError as error:
            raise ValueError(f"{filePath}: {error}") from error

    if values.shape[1] != len(columns) or "" in columns or not np.isfinite(values).all():
        raise ValueError(f"{filePath}: check the gene names and expression values.")

    df_data = pd.DataFrame(values, columns=columns)

    return df_data

def getADJ(connections_df, columns):
    adj = np.zeros((len(columns), len(columns)), dtype=np.float32) 

    for _ , row  in connections_df.iterrows():  
        source = row.iloc[0]
        target = row.iloc[1]
        sign = row.iloc[2]

        if sign == "+" or sign == "-" or sign == "?": 
            source_ind = columns.get_loc(source)
            trg_ind = columns.get_loc(target)   
            adj[source_ind, trg_ind] = 1

    return torch.from_numpy(adj)  


def custom_bce_loss(probs: torch.Tensor, targets: torch.Tensor, w_pos: float = 1, eps: float = 1e-7): 

    # Clamp probabilities to avoid log(0)
    probs_clamped = torch.clamp(probs, min=eps, max=1.0 - eps)

    loss = -(w_pos * targets * torch.log(probs_clamped) + (1.0 - targets) * torch.log(1.0 - probs_clamped))

    return torch.mean(loss) 


def getCounts(adjacency_matrix):

    n_ones = (adjacency_matrix == 1).sum().item()
    n_zeros = (adjacency_matrix == 0).sum().item()

    return n_ones, n_zeros


def getLossWeigths(adjacency_matrices, gamma=0.75, eps=1e-8):

    n_ones_total = 0
    n_zeros_total = 0

    for adj in adjacency_matrices:
        n_ones, n_zeros = getCounts(adj)
        n_ones_total += n_ones
        n_zeros_total += n_zeros

    ratio = n_zeros_total / (n_ones_total + eps)
    w_pos = ratio ** gamma

    return w_pos


def save_results(data, file_name):
    # Replace the previous checkpoint only after the new file has finished writing
    file_path = os.path.join(results_folder_path, file_name)
    torch.save(data, file_path + ".tmp")
    os.replace(file_path + ".tmp", file_path)  


def main():

    print(DEVICE)

    features_per_gene = 64
    steps = 48
    batch_size = 64
    n_epochs = 2000
    load_model = True 

    model_path = os.path.join(results_folder_load_model_path, "model_state.pkl")
    if load_model and not os.path.isfile(model_path):
        raise FileNotFoundError(model_path) 

    # Training dataset
    grn_sizes = [8, 16, 32, 64]
    folders = ["Mus_musculus_subnetworks", "Mus_musculus_subnetworks", "Mus_musculus_subnetworks", "Mus_musculus_subnetworks"] 

    network_names = ["Mus_musculus", "Mus_musculus", "Mus_musculus", "Mus_musculus"] 
    network_ids_list = [list(range(1, 51)), list(range(1, 126)), list(range(1, 501)), list(range(1, 2001))]

    train_dataset = GRNDataset(
        folder_names=folders,
        network_names=network_names,
        network_ids_list=network_ids_list,
        grn_sizes=grn_sizes,
        steps=steps,
        data_folder="data_augment"
    )

    bucket_sampler = AugmentedBucketBatchSampler(train_dataset, batch_size=batch_size, shuffle=True)

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=bucket_sampler
    )

    encoder_model = TIDeAL(features_per_gene)
    if load_model:
        state_dict = torch.load(model_path, weights_only=True) 
        encoder_model.load_state_dict(state_dict)
    encoder_model.to(DEVICE) 

    # Validation dataset, without augmentation
    validation_dataset = None
    validation_message = "Validation disabled."

    if VALIDATE:

        folders = []
        network_names = []
        grn_sizes = []
        network_ids_list = []

        for folder_name, network_name in [("Bacillus_subtilis", "Bacillus_subtilis"), ("E_coli", "Ecoli"), ("Yeast", "Yeast"), ("Mycobacterium_tuberculosis", "Mycobacterium_tuberculosis")]:

            for grn_size, network_ids in VALID_LIST.items():
                folders.append(f"{folder_name}_subnetworks")
                network_names.append(network_name)
                grn_sizes.append(grn_size)
                network_ids_list.append(network_ids)

        validation_dataset = GRNDataset(
            folder_names=folders,
            network_names=network_names,
            network_ids_list=network_ids_list,
            grn_sizes=grn_sizes,
            steps=steps,
            data_folder="data_star"
        ) 


    optimizer = torch.optim.AdamW(encoder_model.parameters(), lr=0.001, weight_decay=0.0001, betas=(0.5, 0.99))
    scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)

    os.makedirs(results_folder_path, exist_ok=True)
    output_path = os.path.join(results_folder_path, "output.txt")

    with open(output_path, "w", encoding="utf-8") as output:

        def log(out_str):
            print(out_str, flush=True)
            print(out_str, file=output, flush=True)

        log(f"Run 5 | Device: {DEVICE} | Initial weights: {model_path if load_model else 'random'}")
        log(f"Networks: {len(train_dataset)} | Epochs: {n_epochs} | Batch size: {batch_size} | Batches: {len(train_loader)}")
        log(f"Modes: {MODES} | Steps: {MIN_STEPS}-{steps} | Time series: {MIN_SERIES}-{MAX_SERIES} | Noise: {NOISE_STD}")

        if validation_dataset is None:
            log(validation_message)

        log("\n--- Starting Training ---")
        encoder_model.train()

        all_adj = [sample[1] for sample in train_dataset.samples]
        wpos_global = getLossWeigths(all_adj)

        for epoch in range(n_epochs):
            epoch_loss = 0.0
            current_lr = optimizer.param_groups[0]["lr"]

            for batch_ts, adj_truth, net_id_tuple in train_loader:

                wpos_local = getLossWeigths([adj_truth])

                batch_ts = batch_ts.to(DEVICE) 
                adj_truth = adj_truth.to(DEVICE)   

                optimizer.zero_grad()  
                A, adj_list = encoder_model(batch_ts) 

                loss = custom_bce_loss(A, adj_truth, w_pos=0.5 * wpos_local + 0.5 * wpos_global)

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss for batch {batch_ts.shape} starting with {net_id_tuple[0]}")

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * batch_ts.shape[0]   

            scheduler.step()

            avg_loss = epoch_loss / len(train_dataset)
            log(f"Epoch {epoch+1:06d} | Average Loss: {avg_loss:.6f} | LR: {current_lr:.7g} | Buckets: {len(bucket_sampler.buckets)}")

            if (epoch + 1) % 25 == 0 or epoch + 1 == n_epochs:
                cpu_state_dict = {k: v.detach().cpu() for k, v in encoder_model.state_dict().items()}
                save_results(cpu_state_dict, "model_state.pkl")

        log("Model weights successfully saved.")

        if validation_dataset is None:
            return 

        log("\n--- Validating on unseen networks ---")
        validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False)

        #put model in eval mode (remove dropout and other settings needed for training) 
        encoder_model.eval()
        with torch.no_grad():

            network_predictions = {}

            for batch_ts, adj_truth, net_id_tuple in validation_loader:

                batch_ts = batch_ts.to(DEVICE)
                adj_truth = adj_truth.to(DEVICE)
                net_id = net_id_tuple[0] 

                A_pred, _ = encoder_model(batch_ts)

                scores = A_pred.cpu().numpy()
                threshold = 0.5
                A_pred = (scores >= threshold).astype(np.float32)

                network_predictions[net_id] = {"Pred": A_pred, "True": adj_truth, "Scores": scores}

                # Keep the original validation metrics, including the diagonal
                y_true = adj_truth.cpu().numpy().astype(int).flatten()
                y_pred = A_pred.astype(int).flatten()

                accuracy = accuracy_score(y_true, y_pred)
                precision = precision_score(y_true, y_pred, zero_division=0)
                recall = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)

                log(f"Metrics for {net_id}") 
                log(f"Accuracy:  {accuracy:.4f}")
                log(f"Precision: {precision:.4f}")
                log(f"Recall:    {recall:.4f}")
                log(f"F1 Score:  {f1:.4f}")

        save_results(network_predictions, "predictions_ground_truth.pkl")
        log("Model predictions and ground truths successfully saved.")


if __name__ == "__main__":
    main()  