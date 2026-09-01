import os
import numpy as np
import tensorflow_datasets as tfds
from sklearn.model_selection import train_test_split

def prepare_data():
    os.makedirs('data', exist_ok=True)
    
    # Download SVHN cropped digit dataset
    ds_train, ds_test = tfds.load('svhn_cropped', split=['train', 'test'], as_supervised=True, batch_size=-1)
    
    X_train_full, y_train_full = tfds.as_numpy(ds_train)
    X_test, y_test = tfds.as_numpy(ds_test)
    
    # Normalize images [0, 1]
    X_train_full = X_train_full.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0
    
    # Create Train/Val split (80/20)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )
    
    np.save('data/X_train.npy', X_train)
    np.save('data/y_train.npy', y_train)
    np.save('data/X_val.npy', X_val)
    np.save('data/y_val.npy', y_val)
    np.save('data/X_test.npy', X_test)
    np.save('data/y_test.npy', y_test)
    
    print("SVHN data preparation complete. Files saved in data/ directory.")

if __name__ == '__main__':
    prepare_data()