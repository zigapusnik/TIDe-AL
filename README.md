# TIDe-AL

**Time-series Inference with Deep Embeddings and Self-Attention Layers**

TIDe-AL infers directed gene regulatory networks from time-series gene expression data. A shared LSTM embeds each gene’s response over time. The model then alternates between scoring gene pairs and using those scores to guide self-attention.     

[Model architecture](TIDe_AL/model.py) · [Pretrained weights](results/results_run_4/model_state.pkl) · [Test data](data_test/Corynebacterium_glutamicum_subnetworks_64) · [MIT license](LICENSE)

## Run the pretrained model

The repository includes 10 simulated *Corynebacterium glutamicum* networks generated with GeneNetWeaver. Each network has **64 genes, 10 trajectories and 48 time points per trajectory**.

The example runs on CPU and was tested with Python 3.12 and PyTorch 2.6.

```bash
git clone https://github.com/zigapusnik/TIDe-AL.git
cd TIDe-AL
pip install torch numpy pandas scikit-learn
```

Save the following as `predict.py` in the repository root and run `python predict.py`. It loads the Run 4 weights and saves one 64 × 64 score matrix per network in `predictions/`.

```python
import os
import pandas as pd
import torch

from TIDe_AL.model import TIDeAL
from train_model_augment import readTimeSeriesFile

data_dir = os.path.join("data_test", "Corynebacterium_glutamicum_subnetworks_64")
model_path = os.path.join("results", "results_run_4", "model_state.pkl")
output_dir = "predictions"
os.makedirs(output_dir, exist_ok=True)

model = TIDeAL(features_per_gene=64)
weights = torch.load(model_path, map_location="cpu", weights_only=True)
model.load_state_dict(weights)
model.eval()

with torch.no_grad():
    for i in range(1, 11):
        name = f"Corynebacterium_glutamicum-{i}"
        file_path = os.path.join(data_dir, f"{name}_dream4_timeseries.tsv")
        df = readTimeSeriesFile(file_path) 
        expression = df.drop(columns="Time")
        genes = expression.columns

        # Input dimensions are batch, trajectories, time points and genes.
        x = torch.tensor(expression.to_numpy(), dtype=torch.float32)
        scores, _ = model(x.reshape(1, 10, 48, 64))

        network = pd.DataFrame(scores[0].numpy(), index=genes, columns=genes)
        path = os.path.join(output_dir, f"{name}_scores.tsv")
        network.to_csv(path, sep="\t", index_label="Regulator")
        print(f"Saved {path}")
```

## Read the predictions

Each row represents a **regulator** and each column a **target**. In network 1, the model scores G4 → G9 much higher than the reverse direction.

| Candidate edge | Row | Column | Run 4 score |
|---|---|---|---:|
| G4 → G9 | G4 | G9 | 0.985518 |
| G9 → G4 | G9 | G4 | 0.000003 |

Higher scores indicate stronger support for an edge. TIDe-AL predicts edge presence without distinguishing activation from repression. The [signed reference network](data_test/Corynebacterium_glutamicum_subnetworks_64/Corynebacterium_glutamicum-1_goldstandard_signed.tsv) lists G4 → G9 as an activating interaction.
