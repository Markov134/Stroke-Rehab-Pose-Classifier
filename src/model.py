import numpy as np
import pandas as pd
from keras.models import Sequential
from keras.layers import Dense, Dropout, LSTM, Input
from keras.optimizers import Adam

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
)

archive.close()

''' get data from the csv file '''
manifest = pd.read_csv('data/split_manifest.csv', dtype={'subject_id': str, 'cohort': str, 'split': str})

train_subjects = set(manifest.loc[manifest['split'] == 'train_val', 'subject_id'])
train_mask = np.isin(subject_ids, list(train_subjects))

X_train = X[train_mask]
Y_train = Y[train_mask] - 1

def LSTM_model(n_window: int = 30, joint_coordinates: int = 75, num_classes: int = 4):
    model = Sequential()
    model.add(Input(shape=(n_window, joint_coordinates)))
    model.add(LSTM(128, activation='tanh', return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(64, activation='tanh'))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(optimizer=Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    return model