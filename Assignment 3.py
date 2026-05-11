# === Import packages ===
import os
import sys
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch import optim
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix


# === Saves all printed output to text file ===
class Tee:
    def __init__(self, *files):
        self.files = files
    
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()

timestamp = time.strftime('%Y-%m-%d_%H-%M-%S')
dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(dir, f'output_{timestamp}.txt')

f = open(file_path ,'w')
sys.stdout = Tee(sys.stdout, f)


# === Set repeatability ===
seed = 42
# NumPY
np.random.seed(seed)
# Torch
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
generator = torch.Generator()
generator.manual_seed(seed)


# === Initial settings ===
start = time.time()
print(f'Start Time: {time.strftime('%H:%M:%S', time.localtime(start))}\n\n')
folder = 'C:/Users/nevil/OneDrive/UniSQ/2026 - Trimester 1/CSC6201 - Deep Learning/Assignment 1/20241/'
train_files = ['train-01.npz', 'train-02.npz', 'train-03.npz', 'train-04.npz', 'train-05.npz', 'train-06.npz', 'train-07.npz', 'train-08.npz', 'train-09.npz', 'train-10.npz']
valid_files = ['train-11.npz', 'train-12.npz', 'train-13.npz']
test_files = ['test-01.npz', 'test-02.npz', 'test-03.npz', 'test-04.npz']
signal_labels = ['EEG1', 'EEG2', 'EEG3', 'EOG1', 'EOG2', 'EMG']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # Use GPU if avaliable
batch_size = 32
lr = 1e-4               # learning rate
num_epochs = 100        # maximum training epochs
early_stopping = True   # enable early stopping
patience = 15           # early stopping lag


# === Dataset class/Load functions === 
class dataset1D(Dataset):
    def __init__(self, data, label):
        super().__init__()
        self.x = torch.from_numpy(data).float()
        self.y = torch.from_numpy(label).long()

    def __getitem__(self, idx):
        #override this function
        return self.x[idx], self.y[idx]

    def __len__(self):
        #override this function
        return self.y.shape[0]

class dataset1D_seq(Dataset):
    def __init__(self, data, labels, seq_len):
        super().__init__()
        self.x = torch.from_numpy(data).float()
        self.y = torch.from_numpy(labels).long()
        self.seq_len = seq_len

    def __len__(self):
        return len(self.y) - self.seq_len + 1

    def __getitem__(self, idx):
        x_seq = self.x[idx:idx + self.seq_len]             # (seq_len, channels, samples)
        y_target = self.y[idx + self.seq_len - 1]          # predict last epoch
        return x_seq, y_target

def prepare_dataset(folder, filename):
    # This function combines EEG, EOG, and EMG signals into a unified multi‑channel dataset and formats it for torch neural network training.
    data = np.load(folder + filename)
    eeg = data['eeg']#[[0,2]]
    eog = data['eog']#[[0]]
    emg = data['emg']
    y = data['label']
    stacked = np.vstack([eeg, eog, emg])
    X = np.moveaxis(stacked, 0, 1)
    return X, y

def load_files(folder, file_list, plot_file = -1):
    X_set_list = []
    y_set_list = []

    for i, file in enumerate(file_list):
        X, y = prepare_dataset(folder, file)
        X_set_list.append(X)
        y_set_list.append(y)

        if i == plot_file:
            plt.figure(figsize = (12, 16))
            plt.tight_layout(pad = 1.0)
            plt.subplots_adjust(hspace = 0.4)

            for i in range(X.shape[1]):
                plt.subplot(X.shape[1], 1, i + 1)
                plt.plot(X[i, 1])
                plt.title(signal_labels[i])
                plt.ylabel('Amplitude')
            #plt.show()
            plt.savefig(os.path.join(dir, f'Input Signals - {file}.png'), bbox_inches='tight')
            plt.close()

            plt.figure(figsize = (12, 4))
            plt.plot(y)
            plt.yticks(np.unique(y))
            plt.title('Sleep State')
            plt.ylabel('Sleep State')

            plt.xlabel('Time')
            plt.tight_layout()
            #plt.show()
            plt.savefig(os.path.join(dir, f'Sleep State - {file}.png'))
            plt.close()

    X_set = np.concatenate(X_set_list, axis = 0)
    y_set = np.concatenate(y_set_list, axis = 0)

    return X_set, y_set

X_train, y_train = load_files(folder, train_files, 1)
X_valid, y_valid = load_files(folder, valid_files)
X_test, y_test = load_files(folder, test_files)

# Data normalisation
mean = X_train.mean(axis = (0, 2), keepdims = True)
std = X_train.std(axis = (0, 2), keepdims = True)

X_train = (X_train - mean) / std
X_valid = (X_valid - mean) / std
X_test = (X_test - mean) / std

# General dataset info and set tensor class weights
classes, count_per_class = np.unique(y_train, return_counts = True)
num_classes = len(classes)
train_segments, channels, samples = X_train.shape

class_weights = len(y_train) / (num_classes * count_per_class)
class_weights = torch.tensor(class_weights, dtype = torch.float32).to(device)


# == Define Neural Network Models ==
# A 'debug' setting has been added to allow the printing of the layer shape at each step
# Baseline CNNs
# 1D --> Classifier
class CNN_1D(nn.Module):
    def __init__(self, channels, samples, num_classes):
        super().__init__()
        self.conv_1d = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size = 50, stride = 3, padding = 3),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),
            nn.MaxPool1d(6, stride = 6),

            nn.Conv1d(128, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),
        )

        with torch.no_grad():
                dummy = torch.zeros(1, channels, samples)
                dummy = self.conv_1d(dummy)
                flattened_size = dummy.view(1, -1).shape[1]

        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(flattened_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x, debug = False):
        if debug:
            print('\n   Model Layer Shapes')
            print('   ------------------')
            print(f'    Input: {x.shape}')

        for i, layer in enumerate(self.conv_1d):
            x = layer(x)
            if debug:
                print(f'    1D Convolution {i} ({layer.__class__.__name__}): {x.shape}')

        x = self.flatten(x)
        if debug:
            print(f'\n    Flatten: {x.shape}\n')

        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if debug:
                print(f'    Classifier {i} ({layer.__class__.__name__}): {x.shape}')

        if debug:
            print('   ------------------\n')

        return x

# 1D + 2D -> Classifier
class CNN_1D_2D(nn.Module):
    def __init__(self, channels, samples, num_classes):
        super().__init__()

        # 1D CNN branch: temporal features
        self.conv_1d = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size = 50, stride = 3, padding = 3),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),
            nn.MaxPool1d(6, stride = 6),

            nn.Conv1d(128, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),
        )

        # 2D CNN branch: channel-time relationships
        self.conv_2d = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size = (channels, 50), stride = (1, 3), padding = (0, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),

            nn.Conv2d(64, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 6), stride = (1, 6)),

            nn.Conv2d(128, 256, kernel_size = (1, 2)),
            nn.ReLU(),

            nn.Conv2d(256, 256, kernel_size = (1, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),
        )

        self.flatten = nn.Flatten()

        # Work out flattened sizes automatically
        with torch.no_grad():
            dummy = torch.zeros(1, channels, samples)

            dummy_1d = self.conv_1d(dummy)
            flat_1d = dummy_1d.view(1, -1).shape[1]

            dummy_2d = dummy.unsqueeze(1)
            dummy_2d = self.conv_2d(dummy_2d)
            flat_2d = dummy_2d.view(1, -1).shape[1]

            combined_size = flat_1d + flat_2d

        self.classifier = nn.Sequential(
            nn.Linear(combined_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x, debug = False):
        if debug:
            print("\nModel Layer Shapes")
            print("------------------")
            print(f"Input: {x.shape}")

        # 1D branch
        x1 = x
        for i, layer in enumerate(self.conv_1d):
            x1 = layer(x1)
            if debug:
                print(f'    1D Convolution {i} ({layer.__class__.__name__}): {x1.shape}')

        x1 = self.flatten(x1)
        if debug:
            print(f"1D branch flattened: {x1.shape}")

        # 2D branch
        x2 = x.unsqueeze(1)
        for i, layer in enumerate(self.conv_2d):
            x2 = layer(x2)
            if debug:
                print(f'    2D Convolution {i} ({layer.__class__.__name__}): {x2.shape}')

        x2 = self.flatten(x2)
        if debug:
            print(f"2D branch flattened: {x2.shape}")

        # Combine features
        x = torch.cat((x1, x2), dim = 1)

        if debug:
            print(f"Combined features: {x.shape}")

        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if debug:
                print(f'    Classifier {i} ({layer.__class__.__name__}): {x.shape}')

        if debug:
            print(f"Output: {x.shape}")
            print("------------------\n")

        return x

# 1D + 2D + 3D -> Classifier
class CNN_1D_2D_3D(nn.Module):
    def __init__(self, channels, samples, num_classes, seq_len):
        super().__init__()

        # 1D CNN branch: temporal features
        self.conv_1d = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size = 50, stride = 3, padding = 3),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),
            nn.MaxPool1d(6, stride = 6),

            nn.Conv1d(128, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),
        )

        # 2D CNN branch: inter-channel, temporal relationships
        self.conv_2d = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size = (channels, 50), stride = (1, 3), padding = (0, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),

            nn.Conv2d(64, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 6), stride = (1, 6)),

            nn.Conv2d(128, 256, kernel_size = (1, 2)),
            nn.ReLU(),

            nn.Conv2d(256, 256, kernel_size = (1, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),
        )

        # 3D CNN branch: sequence-channel-time relationships
        self.conv_3d = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size = (3, channels, 50), stride = (1, 1, 3), padding = (1, 0, 3)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size = (1, 1, 4), stride = (1, 1, 4)),
            nn.Dropout(0.2),

            nn.Conv3d(32, 64, kernel_size = (3, 1, 6), padding = (1, 0, 2)),
            nn.ReLU(),

            nn.Conv3d(64, 128, kernel_size = (3, 1, 6), padding = (1, 0, 2)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size = (1, 1, 6), stride = (1, 1, 6)),

            nn.Conv3d(128, 256, kernel_size = (1, 1, 2)),
            nn.ReLU(),

            nn.Conv3d(256, 256, kernel_size = (1, 1, 2)),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.flatten = nn.Flatten()

        # Work out flattened sizes automatically
        with torch.no_grad():
            dummy = torch.zeros(1, seq_len, channels, samples)

            # final epoch only for 1D
            dummy_last = dummy[:, -1, :, :]
            dummy_1d = self.conv_1d(dummy_last)
            flat_1d = dummy_1d.view(1, -1).shape[1]

            # final epoch only for 2D
            dummy_2d = dummy_last.unsqueeze(1)
            dummy_2d = self.conv_2d(dummy_2d)
            flat_2d = dummy_2d.view(1, -1).shape[1]

            # full sequence for 3D
            dummy_3d = dummy.unsqueeze(1)
            dummy_3d = self.conv_3d(dummy_3d)
            flat_3d = dummy_3d.view(1, -1).shape[1]

            combined_size = flat_1d + flat_2d + flat_3d

        self.classifier = nn.Sequential(
            nn.Linear(combined_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x, debug = False):
        if debug:
            print("\nModel Layer Shapes")
            print("------------------")
            print(f"Input: {x.shape}")

        # Use final epoch for 1D and 2D branches
        x_last = x[:, -1, :, :]

        # 1D branch
        x1 = x_last
        for i, layer in enumerate(self.conv_1d):
            x1 = layer(x1)
            if debug:
                print(f'    1D Convolution {i} ({layer.__class__.__name__}): {x1.shape}')
        x1 = self.flatten(x1)
        if debug:
            print(f"1D branch flattened: {x1.shape}")

        # 2D branch
        x2 = x_last.unsqueeze(1)
        for i, layer in enumerate(self.conv_2d):
            x2 = layer(x2)
            if debug:
                print(f'    2D Convolution {i} ({layer.__class__.__name__}): {x2.shape}')
        x2 = self.flatten(x2)
        if debug:
            print(f"2D branch flattened: {x2.shape}")

        # 3D branch
        x3 = x.unsqueeze(1)
        for i, layer in enumerate(self.conv_3d):
            x3 = layer(x3)
            if debug:
                print(f'    3D Convolution {i} ({layer.__class__.__name__}): {x3.shape}')
        x3 = self.flatten(x3)
        if debug:
            print(f"3D branch flattened: {x3.shape}")

        # Combine features
        x = torch.cat((x1, x2, x3), dim = 1)

        if debug:
            print(f"Combined features: {x.shape}")

        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if debug:
                print(f'    Classifier {i} ({layer.__class__.__name__}): {x.shape}')

        if debug:
            print(f"Output: {x.shape}")
            print("------------------\n")

        return x

# RNN inclusions
# (1D --> RNN) + 2D -> Classifier
class CNN_1D_RNN_2D(nn.Module):
    def __init__(self, channels, samples, num_classes, seq_len, hidden_size = 128, num_layers = 1):
        super().__init__()

        # 1D CNN branch: temporal features
        self.conv_1d = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size = 50, stride = 3, padding = 3),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),
            nn.MaxPool1d(6, stride = 6),

            nn.Conv1d(128, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),
        )

        # 2D CNN branch: inter-channel, temporal relationships
        self.conv_2d = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size = (channels, 50), stride = (1, 3), padding = (0, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),

            nn.Conv2d(64, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 6), stride = (1, 6)),

            nn.Conv2d(128, 256, kernel_size = (1, 2)),
            nn.ReLU(),

            nn.Conv2d(256, 256, kernel_size = (1, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),
        )

        self.flatten = nn.Flatten()

        # Work out flattened sizes automatically
        with torch.no_grad():
            dummy = torch.zeros(1, seq_len, channels, samples)

            # final epoch only for 1D
            dummy_last = dummy[:, -1, :, :]
            dummy_1d = self.conv_1d(dummy_last)
            flat_1d = dummy_1d.view(1, -1).shape[1]

            # final epoch only for 2D
            dummy_2d = dummy_last.unsqueeze(1)
            dummy_2d = self.conv_2d(dummy_2d)
            flat_2d = dummy_2d.view(1, -1).shape[1]

        self.rnn = nn.GRU(
            input_size = flat_1d,
            hidden_size = hidden_size,
            num_layers = num_layers,
            batch_first = True,
            dropout = 0.2 if num_layers > 1 else 0
        )

        cnn_feature_size = hidden_size + flat_2d

        self.classifier = nn.Sequential(
            nn.Linear(cnn_feature_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x, debug = False):
        if debug:
            print("\nModel Layer Shapes")
            print("------------------")
            print(f"Input: {x.shape}")

        batch_size, seq_len, channels, samples = x.shape

        # reshape for CNN per epoch
        x_epochs = x.reshape(batch_size * seq_len, channels, samples)
        if debug:
            print(f"Reshaped for CNN: {x_epochs.shape}")

        # 1D branch
        x1 = x_epochs
        for i, layer in enumerate(self.conv_1d):
            x1 = layer(x1)
            if debug:
                print(f'    1D Convolution {i} ({layer.__class__.__name__}): {x1.shape}')
        x1 = x1.view(batch_size, seq_len, -1)
        if debug:
            print(f"1D branch reshaped: {x1.shape}")

        # RNN over epoch sequence
        x1, _ = self.rnn(x1)
        if debug:
            print(f"RNN output: {x1.shape}")

        # use final RNN time step
        x1 = x1[:, -1, :]
        if debug:
            print(f"Final RNN timestep: {x1.shape}")

        # 2D branch
        x2 = x_epochs.unsqueeze(1)
        for i, layer in enumerate(self.conv_2d):
            x2 = layer(x2)
            if debug:
                print(f'    2D Convolution {i} ({layer.__class__.__name__}): {x2.shape}')
        x2 = x2.view(batch_size, seq_len, -1)
        if debug:
            print(f"2D branch reshaped: {x2.shape}")

        # use final epoch from 2D branch
        x2 = x2[:, -1, :]
        if debug:
            print(f"Final 2D timestep: {x2.shape}")

        # combine per-epoch CNN features
        x = torch.cat((x1, x2), dim = 1)
        if debug:
            print(f"Combined 1D+RNN & 2D sequence features: {x.shape}")

        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if debug:
                print(f'    Classifier {i} ({layer.__class__.__name__}): {x.shape}')

        if debug:
            print(f"Output: {x.shape}")
            print("------------------\n")

        return x

# (1D + 2D) --> RNN -> Classifier
class CNN_1D_2D_RNN(nn.Module):
    def __init__(self, channels, samples, num_classes, seq_len, hidden_size = 128, num_layers = 1):
        super().__init__()

        # 1D CNN branch: temporal features
        self.conv_1d = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size = 50, stride = 3, padding = 3),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),
            nn.MaxPool1d(6, stride = 6),

            nn.Conv1d(128, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),
        )

        # 2D CNN branch: inter-channel, temporal relationships
        self.conv_2d = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size = (channels, 50), stride = (1, 3), padding = (0, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),

            nn.Conv2d(64, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 6), stride = (1, 6)),

            nn.Conv2d(128, 256, kernel_size = (1, 2)),
            nn.ReLU(),

            nn.Conv2d(256, 256, kernel_size = (1, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),
        )

        self.flatten = nn.Flatten()

        # Work out flattened sizes automatically
        with torch.no_grad():
            dummy = torch.zeros(1, seq_len, channels, samples)

            # final epoch only for 1D
            dummy_last = dummy[:, -1, :, :]
            dummy_1d = self.conv_1d(dummy_last)
            flat_1d = dummy_1d.view(1, -1).shape[1]

            # final epoch only for 2D
            dummy_2d = dummy_last.unsqueeze(1)
            dummy_2d = self.conv_2d(dummy_2d)
            flat_2d = dummy_2d.view(1, -1).shape[1]

            cnn_feature_size = flat_1d + flat_2d

        self.rnn = nn.GRU(
            input_size = cnn_feature_size,
            hidden_size = hidden_size,
            num_layers = num_layers,
            batch_first = True
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x, debug = False):
        if debug:
            print("\nModel Layer Shapes")
            print("------------------")
            print(f"Input: {x.shape}")

        batch_size, seq_len, channels, samples = x.shape

        # reshape for CNN per epoch
        x_epochs = x.reshape(batch_size * seq_len, channels, samples)
        if debug:
            print(f"Reshaped for CNN: {x_epochs.shape}")

        # 1D branch
        x1 = x_epochs
        for i, layer in enumerate(self.conv_1d):
            x1 = layer(x1)
            if debug:
                print(f'    1D Convolution {i} ({layer.__class__.__name__}): {x1.shape}')
        x1 = x1.view(batch_size, seq_len, -1)
        if debug:
            print(f"1D branch reshaped: {x1.shape}")

        # 2D branch
        x2 = x_epochs.unsqueeze(1)
        for i, layer in enumerate(self.conv_2d):
            x2 = layer(x2)
            if debug:
                print(f'    2D Convolution {i} ({layer.__class__.__name__}): {x2.shape}')
        x2 = x2.view(batch_size, seq_len, -1)
        if debug:
            print(f"2D branch reshaped: {x2.shape}")

        # combine per-epoch CNN features
        x_seq = torch.cat((x1, x2), dim = 2)
        if debug:
            print(f"Combined CNN sequence features: {x_seq.shape}")

        # RNN over epoch sequence
        rnn_out, _ = self.rnn(x_seq)
        if debug:
            print(f"RNN output: {rnn_out.shape}")

        # use final RNN time step
        x = rnn_out[:, -1, :]
        if debug:
            print(f"Final RNN timestep: {x.shape}")

        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if debug:
                print(f'    Classifier {i} ({layer.__class__.__name__}): {x.shape}')

        if debug:
            print(f"Output: {x.shape}")
            print("------------------\n")

        return x

# (1D + 2D --> RNN) + 3D -> Classifier
class CNN_1D_2D_RNN_3D(nn.Module):
    def __init__(self, channels, samples, num_classes, seq_len, hidden_size = 128, num_layers = 1):
        super().__init__()

        # 1D CNN branch: temporal features
        self.conv_1d = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size = 50, stride = 3, padding = 3),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),

            nn.Conv1d(128, 128, kernel_size = 6, stride = 1, padding = 2),
            nn.ReLU(),
            nn.MaxPool1d(6, stride = 6),

            nn.Conv1d(128, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size = 2, stride = 1, padding = 0),
            nn.ReLU(),
            nn.MaxPool1d(4, stride = 4),
            nn.Dropout(0.2),
        )

        # 2D CNN branch: inter-channel, temporal relationships
        self.conv_2d = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size = (channels, 50), stride = (1, 3), padding = (0, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),

            nn.Conv2d(64, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size = (1, 6), padding = (0, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 6), stride = (1, 6)),

            nn.Conv2d(128, 256, kernel_size = (1, 2)),
            nn.ReLU(),

            nn.Conv2d(256, 256, kernel_size = (1, 2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (1, 4), stride = (1, 4)),
            nn.Dropout(0.2),
        )

        # 3D CNN branch: sequence-channel-time relationships
        self.conv_3d = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size = (3, channels, 50), stride = (1, 1, 3), padding = (1, 0, 3)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size = (1, 1, 4), stride = (1, 1, 4)),
            nn.Dropout(0.2),

            nn.Conv3d(32, 64, kernel_size = (3, 1, 6), padding = (1, 0, 2)),
            nn.ReLU(),

            nn.Conv3d(64, 128, kernel_size = (3, 1, 6), padding = (1, 0, 2)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size = (1, 1, 6), stride = (1, 1, 6)),

            nn.Conv3d(128, 256, kernel_size = (1, 1, 2)),
            nn.ReLU(),

            nn.Conv3d(256, 256, kernel_size = (1, 1, 2)),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.flatten = nn.Flatten()

        # Work out flattened sizes automatically
        with torch.no_grad():
            dummy = torch.zeros(1, seq_len, channels, samples)

            # final epoch only for 1D
            dummy_last = dummy[:, -1, :, :]
            dummy_1d = self.conv_1d(dummy_last)
            flat_1d = dummy_1d.view(1, -1).shape[1]

            # final epoch only for 2D
            dummy_2d = dummy_last.unsqueeze(1)
            dummy_2d = self.conv_2d(dummy_2d)
            flat_2d = dummy_2d.view(1, -1).shape[1]

            # full sequence for 3D
            dummy_3d = dummy.unsqueeze(1)
            dummy_3d = self.conv_3d(dummy_3d)
            flat_3d = dummy_3d.view(1, -1).shape[1]

            cnn_feature_size = flat_1d + flat_2d

        self.rnn = nn.GRU(
            input_size = cnn_feature_size,
            hidden_size = hidden_size,
            num_layers = num_layers,
            batch_first = True
        )

        combined_size = hidden_size + flat_3d

        self.classifier = nn.Sequential(
            nn.Linear(combined_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x, debug = False):
        if debug:
            print("\nModel Layer Shapes")
            print("------------------")
            print(f"Input: {x.shape}")

        batch_size, seq_len, channels, samples = x.shape

        # reshape for CNN per epoch
        x_epochs = x.reshape(batch_size * seq_len, channels, samples)
        if debug:
            print(f"Reshaped for CNN: {x_epochs.shape}")

        # 1D branch
        x1 = x_epochs
        for i, layer in enumerate(self.conv_1d):
            x1 = layer(x1)
            if debug:
                print(f'    1D Convolution {i} ({layer.__class__.__name__}): {x1.shape}')
        x1 = x1.view(batch_size, seq_len, -1)
        if debug:
            print(f"1D branch reshaped: {x1.shape}")

        # 2D branch
        x2 = x_epochs.unsqueeze(1)
        for i, layer in enumerate(self.conv_2d):
            x2 = layer(x2)
            if debug:
                print(f'    2D Convolution {i} ({layer.__class__.__name__}): {x2.shape}')
        x2 = x2.view(batch_size, seq_len, -1)
        if debug:
            print(f"2D branch reshaped: {x2.shape}")

        # combine per-epoch CNN features
        x_seq = torch.cat((x1, x2), dim = 2)
        if debug:
            print(f"Combined CNN sequence features: {x_seq.shape}")

        # RNN over epoch sequence
        rnn_out, _ = self.rnn(x_seq)
        if debug:
            print(f"RNN output: {rnn_out.shape}")

        # use final RNN time step
        rnn_features = rnn_out[:, -1, :]
        if debug:
            print(f"Final RNN timestep: {rnn_features.shape}")

        # 3D branch
        x3 = x.unsqueeze(1)
        for i, layer in enumerate(self.conv_3d):
            x3 = layer(x3)
            if debug:
                print(f'    3D Convolution {i} ({layer.__class__.__name__}): {x3.shape}')
        x3 = self.flatten(x3)
        if debug:
            print(f"3D branch flattened: {x3.shape}")

        # Combine RNN & 3D CNN features
        x = torch.cat((rnn_features, x3), dim = 1)

        if debug:
            print(f"Combined RNN & 3D CNN: {x.shape}")

        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if debug:
                print(f'    Classifier {i} ({layer.__class__.__name__}): {x.shape}')

        if debug:
            print(f"Output: {x.shape}")
            print("------------------\n")

        return x

# Functions to create and run models
def create_model(model_name, hidden_size, num_layers, channels, samples, num_classes, lr, class_weights, seq_len):
    match model_name:
        case 'CNN_1D':
            model = CNN_1D(channels = channels, samples = samples, num_classes = num_classes).to(device)
            dataset = '1D'
        case 'CNN_1D_2D':
            model = CNN_1D_2D(channels = channels, samples = samples, num_classes = num_classes).to(device)
            dataset = '1D'
        case 'CNN_1D_RNN_2D':
            model = CNN_1D_RNN_2D(channels = channels, samples = samples, num_classes = num_classes, seq_len = seq_len, hidden_size = hidden_size, num_layers = num_layers).to(device)
            dataset = '1D_seq'
        case 'CNN_1D_2D_RNN':
            model = CNN_1D_2D_RNN(channels = channels, samples = samples, num_classes = num_classes, seq_len = seq_len, hidden_size = hidden_size, num_layers = num_layers).to(device)
            dataset = '1D_seq'
        case 'CNN_1D_2D_3D':
            model = CNN_1D_2D_3D(channels = channels, samples = samples, num_classes = num_classes, seq_len = seq_len).to(device)
            dataset = '1D_seq'
        case 'CNN_1D_2D_RNN_3D':
            model = CNN_1D_2D_RNN_3D(channels = channels, samples = samples, num_classes = num_classes, seq_len = seq_len, hidden_size = hidden_size, num_layers = num_layers).to(device)
            dataset = '1D_seq'


    loss_fn = nn.CrossEntropyLoss(weight = class_weights)
    optimizer = optim.Adam(model.parameters(), lr = lr)

    match dataset:
        case '1D':
            trainset = dataset1D(X_train, y_train)
            validset = dataset1D(X_valid, y_valid)
            testset  = dataset1D(X_test , y_test)
            
            trainloader = DataLoader(trainset, batch_size = batch_size, shuffle = True, generator = generator)
            validloader = DataLoader(validset, batch_size = batch_size, shuffle = False)
            testloader  = DataLoader(testset , batch_size = batch_size, shuffle = False)
        case '1D_seq':
            trainset = dataset1D_seq(X_train, y_train, seq_len)
            validset = dataset1D_seq(X_valid, y_valid, seq_len)
            testset  = dataset1D_seq(X_test , y_test, seq_len)

            trainloader = DataLoader(trainset, batch_size = batch_size, shuffle = True, generator = generator)
            validloader = DataLoader(validset, batch_size = batch_size, shuffle = False)
            testloader  = DataLoader(testset , batch_size = batch_size, shuffle = False)

    return model, optimizer, loss_fn, trainloader, validloader, testloader

def train_model(model, optimizer, loss_fn, train_data, valid_data, num_epochs, patience, early_stopping = True, show_progress = True, debug = False):
    train_start = time.time()
    history = {
        'train_loss': [],
        'valid_loss': [],
        'train_accuracy': [],
        'valid_accuracy': []
    }
    best_train_loss = None
    best_train_accuracy = None
    best_valid_loss = np.inf
    best_valid_accuracy = None
    epochs_without_improvement = 0
    current_epoch = 0
    best_epoch = 0
    best_model_state = copy.deepcopy(model.state_dict())

    for epoch in range(num_epochs):
        # == Training ==
        model.train()
        current_epoch = current_epoch + 1
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for batch_id, (inputs, labels) in enumerate(train_data):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            if debug == True and epoch == 0 and batch_id == 0:
                outputs = model(inputs, debug = True)
            else:
                outputs = model(inputs)
            loss = loss_fn(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss = train_loss + loss.item() * labels.size(0)

            _, preds = outputs.max(dim = 1)
            train_correct = train_correct + (preds == labels).sum().item()
            train_total = train_total + labels.size(0)
        
        train_loss = train_loss / train_total
        train_acc = train_correct / train_total
        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_acc)

        # == Validation ==
        model.eval()
        valid_loss = 0.0
        valid_correct = 0
        valid_total = 0

        with torch.no_grad():
            for inputs, labels in valid_data:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                loss = loss_fn(outputs, labels)

                valid_loss = valid_loss + loss.item() * labels.size(0)

                _, preds = outputs.max(dim = 1)
                valid_correct = valid_correct + (preds == labels).sum().item()
                valid_total = valid_total + labels.size(0)

        valid_loss = valid_loss / valid_total
        valid_acc = valid_correct / valid_total
        history['valid_loss'].append(valid_loss)
        history['valid_accuracy'].append(valid_acc)

        if show_progress == True:
            print(f'Epoch {epoch + 1} of {num_epochs}, training Loss: {train_loss:.4f}, training accuracy: {train_acc:.4f}, validation Loss: {valid_loss:.4f}, validation accuracy: {valid_acc:.4f}')

        # == Early Stopping ==
        if early_stopping == True:
            if valid_loss < best_valid_loss:
                best_epoch = epoch + 1
                best_train_loss = train_loss
                best_train_accuracy = train_acc
                best_valid_loss = valid_loss
                best_valid_accuracy = valid_acc
                epochs_without_improvement = 0
                best_model_state = copy.deepcopy(model.state_dict())
            else:
                epochs_without_improvement = epochs_without_improvement + 1

                if epochs_without_improvement >= patience:
                    print(f'    No improvement for {epochs_without_improvement} epoch(s). Early stopping triggered.')
                    break
        else:
            if valid_loss < best_valid_loss:
                best_epoch = epoch + 1
                best_train_loss = train_loss
                best_train_accuracy = train_acc
                best_valid_loss = valid_loss
                best_valid_accuracy = valid_acc
                epochs_without_improvement = 0

    # restore best model
    if early_stopping == True:
        model.load_state_dict(best_model_state)

    train_end = time.time()
    duration_sec = train_end - train_start
    duration_min = duration_sec / 60

    print('')
    print(f'Runtime:                  {duration_sec:,.0f} seconds ({duration_min:,.1f} minutes)')
    print(f'Total epochs:             {current_epoch}')
    print(f'Best epoch:               {best_epoch}')
    print(f'Best Training loss:       {best_train_loss:,.2f}')
    print(f'Best Training accuracy:   {best_train_accuracy:,.1%}')
    print(f'Best Validation loss:     {best_valid_loss:,.2f}')
    print(f'Best Validation accuracy: {best_valid_accuracy:,.1%}')
    print('')

    return model, history, best_epoch, duration_sec

def train_test_iteration(model_name, seq_len = -1, hidden_size = -1, num_layers = -1, show_progress = True, debug = False):
    if hidden_size > 0:
         title = f'{model_name} ({seq_len}SeqL, {hidden_size}HS, {num_layers}L)'
    else:
        title = model_name

    print('*' * (len(title) + 20))
    print('*' + ' ' * (len(title) + 18) + '*')
    print(f'*         {title}         *')
    print('*' + ' ' * (len(title) + 18) + '*')
    print('*' * (len(title) + 20), '\n')
    # === Train model === 
    print('==================')
    print('=    Settings    =')
    print('==================')
    print(f'Device in use:            {device}')
    print(f'torch version:            {torch.__version__}')
    print(f'Batch size:               {batch_size}')
    print(f'Learning Rate:            {lr}')
    if seq_len > 0:
        print(f'Sequence Length:          {seq_len}')
    if hidden_size > 0:
        print(f'Hidden size:              {hidden_size}')
        print(f'No. of Layers:            {num_layers}')   
    print(f'Maximum number of epochs: {num_epochs}')
    print(f'Early stopping:           {early_stopping}')
    print(f'Early stopping patience:  {patience}')

    print('')
    print('==================')
    print('=    Training    =')
    print('==================')
    print(f'{channels} channels')
    print(f'{samples} samples')
    print(f'{train_segments} training segments')

    # crete and train model
    model, optimizer, loss_fn, trainloader, validloader, testloader = create_model(model_name, hidden_size, num_layers, channels, samples, num_classes, lr, class_weights, seq_len)
    model, history, best_epoch, duration = train_model(model, optimizer, loss_fn, trainloader, validloader, num_epochs, patience, early_stopping = True, show_progress = show_progress, debug = debug)

    # plot training history
    plt.figure(figsize = (12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label = 'Train Loss')
    plt.plot(history['valid_loss'], label = 'Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history['train_accuracy'], label = 'Train Accuracy')
    plt.plot(history['valid_accuracy'], label = 'Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    #plt.show()
    plt.savefig(os.path.join(dir, f'{title} - Train-Validation Loss and Accuracy.png'))
    plt.close()


    # === Test model === 
    print('')
    print('==================')
    print('=  Test Results  =')
    print('==================')
    model.eval()
    y_test = []
    y_pred_classes = []

    with torch.no_grad():
        for inputs, labels in testloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim = 1)

            y_test.extend(labels.cpu().numpy())
            y_pred_classes.extend(preds.cpu().numpy())
            
    cm = confusion_matrix(y_test, y_pred_classes)

    # Collate statistics
    report = classification_report(y_test, y_pred_classes, zero_division = 0)
    report_dict = classification_report(y_test, y_pred_classes, output_dict = True, zero_division = 0)
    cm_norm = cm.astype('float') / cm.sum(axis = 1, keepdims = True)
    cm_offdiag = cm.copy()
    np.fill_diagonal(cm_offdiag, 0)

    print(report)
    print('\nConfusion Matrix\n', cm)
    print('\nConfusion Matrix (normalised)\n', cm_norm)
    print('\nConfusion Matrix (zero diagonal)\n', cm_offdiag)

    full_report.append({
        'model': model_name,
        'seq_len': seq_len,
        'hidden_size': hidden_size,
        'num_layers': num_layers,
        'best_epoch': best_epoch,
        'accuracy': report_dict['accuracy'],
        'macro_precision': report_dict['macro avg']['precision'],
        'weighted_precision': report_dict['weighted avg']['precision'],
        'macro_recall': report_dict['macro avg']['recall'],
        'weighted_recall': report_dict['weighted avg']['recall'],
        'macro_f1': report_dict['macro avg']['f1-score'],
        'weighted_f1': report_dict['weighted avg']['f1-score'],
        'training_duration': duration
    })
    
    plt.figure(figsize = (8, 6))
    plt.imshow(cm_norm, cmap = 'Blues')
    plt.title('Normalized Confusion Matrix')
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.colorbar()
    classes = np.arange(5)
    plt.xticks(classes)
    plt.yticks(classes)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            plt.text(j, i, f'{cm_norm[i, j]:.2f}', ha = 'center', va = 'center', fontsize = 8)
    plt.tight_layout()
    #plt.show()
    plt.savefig(os.path.join(dir, f'{title} - Normalized Confusion Matrix.png'))
    plt.close()

    plt.figure(figsize = (8, 6))
    plt.imshow(cm_offdiag, cmap = 'Reds')
    plt.title('Confusion Matrix Without Diagonal')
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.colorbar()
    classes = np.arange(5)
    plt.xticks(classes)
    plt.yticks(classes)
    for i in range(cm_offdiag.shape[0]):
        for j in range(cm_offdiag.shape[1]):
            if cm_offdiag[i, j] > 0:
                plt.text(j, i, str(cm_offdiag[i, j]), ha = 'center', va = 'center', fontsize = 8)
    plt.tight_layout()
    #plt.show()
    plt.savefig(os.path.join(dir, f'{title} - Confusion Matrix Without Diagonal.png'))
    plt.close()

    print('\n\n\n' + '-' * 100 + '\n\n\n')

full_report = []

# set hyperpareters to loop through
seq_len_loop = [1, 3, 5, 7]#[9, 11, 13]
hidden_size_loop = [256]#[32, 64, 128, 256]
num_layers_loop = [1, 2, 3]

# Baseline CNNs
#train_test_iteration('CNN_1D'       ,show_progress = False, debug = True)
#train_test_iteration('CNN_1D_2D'    ,show_progress = False, debug = True)
#for seq_len in seq_len_loop:
#    train_test_iteration('CNN_1D_2D_3D', seq_len = seq_len, show_progress = False, debug = True)
# RNN inclusions
for seq_len in seq_len_loop:
    for hidden_size in hidden_size_loop:
        for num_layers in num_layers_loop:
            train_test_iteration('CNN_1D_RNN_2D', seq_len = seq_len, hidden_size = hidden_size,  num_layers = num_layers, show_progress = False, debug = True)
for seq_len in seq_len_loop:
    for hidden_size in hidden_size_loop:
        for num_layers in num_layers_loop:
            train_test_iteration('CNN_1D_2D_RNN', seq_len = seq_len, hidden_size = hidden_size,  num_layers = num_layers, show_progress = False, debug = True)
#for seq_len in seq_len_loop:
#    for hidden_size in hidden_size_loop:
#        for num_layers in num_layers_loop:
#            train_test_iteration('CNN_1D_2D_RNN_3D', seq_len = seq_len, hidden_size = hidden_size,  num_layers = num_layers, show_progress = False, debug = True)

df = pd.DataFrame(full_report)
print('Summary of test results')
print('-----------------------')
print(df.to_string())

end = time.time()
duration_sec = end - start
duration_min = duration_sec / 60
print(f'\n\nEnd Time:      {time.strftime('%H:%M:%S', time.localtime(end))}')
print(f'Total Runtime: {duration_sec:,.0f} seconds ({duration_min:,.1f} minutes)')
