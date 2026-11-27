# Federated Learning

Coding assignments for the course **CS-E4740 Federated Learning** at Aalto University. The work uses networked (graph-based) federated learning: each node of an *empirical graph* holds a local dataset and trains a local model. The models are coupled through the graph's edges by total variation regularization.

Several notebooks start from templates provided by the course staff. The `### STUDENT TASK` sections contain my solutions.

## Contents

### `QuizFLFlavors/` – FL Flavors
`FLFlavors.ipynb` builds an empirical graph from four small local datasets (`localdataset*`). Missing values are set to 0. Each node learns a linear model with **FedSGD**. The notebook tries different edge configurations and compares the per-node weights and MSE, to show how the graph structure changes what each node learns.

### `QuizFLAlgo/` – FL Algorithms
`FLAlgorithms.ipynb` applies **FedSGD** to weather data from Finnish Meteorological Institute (FMI) stations (`train/*.csv`, `FMIStationsFedSGD.txt`).
- Each station becomes a node, and is connected to its nearest neighbours by geographic distance.
- For each node, it computes the local sample size and the largest eigenvalue of the local feature matrix's Gram matrix, which bounds the safe learning rate.
- It runs FedSGD (`lrate=0.001`, `regparam=3`, `maxiter=1000`) and plots the learned weights and eigenvalues on a map of the stations.

### `QuizGraphLearning/` – Graph Learning
`QuizGraphLearning.ipynb` loads an empirical graph from `QuizGraphLearning.pickle`. It describes each node by summary statistics of its local data and builds edges with k-nearest neighbours. It then trains **FedRelax** with decision-tree regressors as the local models. Training and validation errors are compared for different edge-weight scales (`refdistance`).

### `Lab 2/` – Client for Federated Averaging
A client program that takes part in **Federated Averaging (FedAvg)** with a course-hosted server.
- `FMI_data.py`: preprocessing. It turns hourly FMI air-temperature readings into daily average daytime (12:00–18:00) temperatures.
- `client_template.py` / `client_template.ipynb`: builds features from the previous 5 days' temperatures to predict the next day's. It fits a linear regression that is regularized toward the global weight vector through data augmentation, then talks to the server with `GET` / `POST` (`FEDAVG`, `TEST`) commands.
- `temp.csv`, `Porvoo_Kilpilahti_satama_test.csv`: training and test temperature data.

> The client was written for a course server (`fljung.cs.aalto.fi`) that is probably no longer online.

## Requirements

- Python 3.7+
- `numpy`, `pandas`, `matplotlib`, `networkx`, `scikit-learn`, `requests`
- Jupyter Notebook or JupyterLab

```bash
pip install numpy pandas matplotlib networkx scikit-learn requests jupyter
```

## Running

Open a notebook from inside its folder so that relative paths resolve:

```bash
cd QuizGraphLearning
jupyter notebook QuizGraphLearning.ipynb
```

Some notebooks (`FLAlgorithms`, `FLFlavors`) read their data straight from the course's public GitHub repository, so they need an internet connection.

## References

- A. Jung, *Federated Learning: From Theory to Practice* – lecture notes and material: <https://github.com/alexjungaalto/FederatedLearning>
