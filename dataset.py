import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import os
import random
import numpy as np

class PreprocessedVideoDataset(Dataset):
    """Clean dataset without augmentation for baseline testing"""
    
    def __init__(self, preprocessed_root, max_sequence_length=100, balance_classes=True):
        if not os.path.exists(preprocessed_root):
            raise FileNotFoundError(f"Preprocessed directory not found: {preprocessed_root}")
        
        self.max_sequence_length = max_sequence_length
        self.data = []
        self.labels = []
        
        real_files = []
        fake_files = []
        
        for label, class_dir in enumerate(["real", "fake"]):
            class_path = os.path.join(preprocessed_root, class_dir)
            if not os.path.exists(class_path):
                print(f"Warning: {class_path} does not exist, skipping...")
                continue
                
            files = []
            for feature_file in os.listdir(class_path):
                if feature_file.endswith('.pt'):
                    full_path = os.path.join(class_path, feature_file)
                    files.append((full_path, label))
            
            if label == 0:  
                real_files = files
            else:  
                fake_files = files
        
        print(f"Found {len(real_files)} real videos, {len(fake_files)} fake videos")
        
        if balance_classes:
            min_samples = min(len(real_files), len(fake_files))
            print(f"Balancing dataset to {min_samples} samples per class")
            
            if len(real_files) > min_samples:
                real_files = random.sample(real_files, min_samples)
            if len(fake_files) > min_samples:
                fake_files = random.sample(fake_files, min_samples)
        
        all_files = real_files + fake_files
        random.shuffle(all_files)
        
        for file_path, label in all_files:
            self.data.append(file_path)
            self.labels.append(label)
        
        print(f"Final dataset size: {len(self.data)} samples")
        print(f"Class distribution - Real: {self.labels.count(0)}, Fake: {self.labels.count(1)}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        feature_path = self.data[idx]
        label = self.labels[idx]
        
        try:
            data = torch.load(feature_path, map_location='cpu')
            features = data['features']
            
            if features.shape[0] > self.max_sequence_length:
                indices = np.linspace(0, features.shape[0]-1, self.max_sequence_length, dtype=int)
                features = features[indices]
            
            return features, torch.tensor(label, dtype=torch.float32)
            
        except Exception as e:
            print(f"Error loading {feature_path}: {e}")
            return torch.zeros((1, 2048)), torch.tensor(label, dtype=torch.float32)

def collate_fn(batch):
    """Custom collate function to handle variable sequence lengths"""
    sequences, labels = zip(*batch)
    
    valid_batch = [(seq, lab) for seq, lab in zip(sequences, labels) if seq.shape[0] > 0]
    
    if not valid_batch:
        return torch.zeros((1, 1, 2048)), torch.tensor([0.0])
    
    sequences, labels = zip(*valid_batch)
    
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0)
    labels = torch.stack(labels)
    
    return padded_sequences, labels