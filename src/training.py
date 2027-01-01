import numpy as np
import pandas as pd
import os
from numpy.lib.stride_tricks import sliding_window_view
from model import *

''' get data from the npz file '''
archive = np.load('data/trsp_processed.npz', allow_pickle=False) # pickle is serialized objects and allow_pickle=False blocks the pickle deserializer.

# combines data (X, Y, Z) of joints for both H and P
X = np.concatenate(
    [archive["healthy_data"], archive["survivor_data"]],
    axis=0,
)

# combines the H and P scores
Y = np.concatenate([archive["healthy_labels"], archive["survivor_labels"]], axis=0,).reshape(-1)

# combines the H and P ids
subject_ids = np.concatenate( 
    [archive["healthy_subject_ids"], archive["survivor_subject_ids"]], 
    axis=0,
).astype(str)

archive.close()

''' get data from the csv file '''
manifest = pd.read_csv('data/split_manifest.csv', dtype={'subject_id': str, 'cohort': str, 'split': str})

train_subjects = set(manifest.loc[manifest['split'] == 'train_val', 'subject_id'])
train_mask = np.isin(subject_ids, list(train_subjects))

test_subjects = set(manifest.loc[manifest["split"] == "test", "subject_id"])
test_mask = np.isin(subject_ids, list(test_subjects))

n_window = 30 # size of windows
steps = 1  # Set equal to window_size for non-overlapping windows

X_windows = []
Y_windows = []

# making the train 3d for LSTM
for subject in np.unique(subject_ids[train_mask]):
    m = train_mask & (subject_ids == subject)
    Xs, Ys = X[m], Y[m]

    if len(Xs) < n_window:
        continue

    # Formula to use to calculate window is (N - W)/S + 1 where N is number of frames, W is window size, S is steps
    for i in range(0, len(Xs) - n_window + 1, steps):
        X_windows.append(Xs[i : i + n_window])
        Y_windows.append(Ys[i + n_window - 1] - 1)

X_train = np.asarray(X_windows, dtype=np.float32)
Y_train = np.asarray(Y_windows, dtype=np.int64)

X_windows = []
Y_windows = []

# making test 3d for LSTM
for subject in np.unique(subject_ids[test_mask]):
    m = test_mask & (subject_ids == subject)
    Xs, Ys = X[m], Y[m]

    if len(Xs) < n_window:
        continue

    for i in range(0, len(Xs) - n_window + 1, steps):
        X_windows.append(Xs[i : i + n_window])
        Y_windows.append(Ys[i + n_window - 1] - 1)

X_test = np.asarray(X_windows, dtype=np.float32)
Y_test = np.asarray(Y_windows, dtype=np.int64)

model = LSTM_model()

model.fit(X_train, Y_train, validation_data=(X_test, Y_test), batch_size=64, epochs=20)

if os.path.exists('models/lstm-RSP.keras'):
    print("Model already exists. Skipping save.")
else:
    # Saves trained model
    # RSP stands for Rehab Stroke Pose
    model.save('models/lstm-RSP.keras')
    print("Model Saved.")