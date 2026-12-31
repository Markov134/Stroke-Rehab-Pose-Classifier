import numpy as np
import pandas as pd
import os
from sklearn.model_selection import GroupShuffleSplit
import json

directory = 'data/data_new/'

subjects = [name for name in os.listdir(directory) if os.path.isdir(directory+name)]

# H is the healthy subjects and P is the survivor subjects
healthy_subjects, survivor_subjects = [], []
healthy_data_set, healthy_labels_set = [], []
survivor_data_set, survivor_labels_set = [], []

missing_joint_files = []

total_joints = 25
joints = range(total_joints) # joints ranging from 0 to 24
invert_data = True

for subject in subjects:
    """ Get Subjects """
    print('Subject: ', subject)
    tasks = [name for name in os.listdir(directory+subject) if os.path.isdir(directory+subject+'/'+name)]

    subject_features = []
    subject_labels = []

    """ Load data and labels"""
    for task in tasks:
        print('loading: ', task)
        joint_file = directory+subject+'/'+task+'/'+'Joint_Positions.csv'

        if not os.path.isfile(joint_file):
            print(task + " doesn't exist")
            missing_joint_files.append(directory+subject+'/'+task)
            continue

        joints_data = pd.read_csv(joint_file, sep=',')
        xyz = joints_data.iloc[:, :3].to_numpy(dtype=np.float32) # turns 3 cols (X, Y, Z) as float32 array

        n_frames = len(xyz) // total_joints # number of complete 25-joint frames
        if n_frames == 0:
            print(f'Skipping {subject}/{task}: too few rows')
            continue

        xyz = xyz[: n_frames * total_joints].reshape(n_frames, total_joints, 3) # reshape into frames
        features = np.zeros((n_frames, 3 * len(joints)), dtype=np.float32) # feature matrix

        for f in range(n_frames):
            for r in joints:
                x, y, z = xyz[f, r, 0], xyz[f, r, 1], xyz[f, r, 2]
                """ x: flip the joinst if necessary """
                if invert_data and 'L' in task:
                    features[f, r] = -x
                else:
                    features[f, r] = x
                """ z """
                features[f, r + len(joints)] = z 
                """ y """
                features[f, r + 2 * len(joints)] = y

        label_file = directory+subject+'/'+task+'/'+'Labels.csv'
        if not os.path.isfile(label_file):
            print('Missing labels for ' + task)
            continue

        print('loading:  ' + task + ' labels')
        labels = pd.read_csv(label_file, sep=',').to_numpy().reshape(-1, 1)
        if len(labels) != len(features):
            print(f"lengths don't match for {subject}/{task}: {len(labels)} vs {len(features)}")
            continue

        subject_features.append(features)
        subject_labels.append(labels)

    if not subject_features:
        continue

    data = np.vstack(subject_features)
    lbl = np.vstack(subject_labels)

    """ Assign data and labels to healthy or survivors"""
    if subject[0] == 'H':
        healthy_subjects.append(subject)
        healthy_data_set.append(data)
        healthy_labels_set.append(lbl)
    elif subject[0] == 'P':
        survivor_subjects.append(subject)
        survivor_data_set.append(data)
        survivor_labels_set.append(lbl)
    print('done\n')

healthy_data = np.vstack(healthy_data_set) if healthy_data_set else np.empty((0, 3 * total_joints))
healthy_labels = np.vstack(healthy_labels_set) if healthy_labels_set else np.empty((0, 1))

healthy_subject = []
for ii, lbl_arr in enumerate(healthy_labels_set):
    healthy_subject.extend([healthy_subjects[ii]] * lbl_arr.shape[0])
health_subject_id = pd.DataFrame(healthy_subject, columns=['subject_id'])

survivor_data = np.vstack(survivor_data_set) if survivor_data_set else np.empty((0, 3 * total_joints))
survivor_labels = np.vstack(survivor_labels_set) if survivor_labels_set else np.empty((0, 1))

survivor_subject = []
for ii, lbl_arr in enumerate(survivor_labels_set):
    survivor_subject.extend([survivor_subjects[ii]] * lbl_arr.shape[0])
survivor_subject_id = pd.DataFrame(survivor_subject, columns=['subject_id'])

# GroupShuffleSplit on H and P subjects separately
if len(healthy_subjects) > 1:
    gss_h = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    h_train_val_idx, h_test_idx = next(gss_h.split(healthy_subjects, groups=healthy_subjects))
    h_train_val = [healthy_subjects[i] for i in h_train_val_idx]
    h_test = [healthy_subjects[i] for i in h_test_idx]
else:
    h_train_val, h_test = healthy_subjects, []

if len(survivor_subjects) > 1:
    gss_p = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    p_train_val_idx, p_test_idx = next(gss_p.split(survivor_subjects, groups=survivor_subjects))
    p_train_val = [survivor_subjects[i] for i in p_train_val_idx]
    p_test = [survivor_subjects[i] for i in p_test_idx]
else:
    p_train_val, p_test = survivor_subjects, []

train_val_subjects = h_train_val + p_train_val
test_subjects = h_test + p_test

out_dir = 'data'
os.makedirs(out_dir, exist_ok=True)

output_files = ['data/split_manifest.csv', 'data/missing_joint_files.json', 'data/trsp_processed.npz']

if not all(os.path.isfile(file) for file in output_files):
    np.savez_compressed(
        os.path.join(out_dir, 'trsp_processed.npz'),
        healthy_data=healthy_data.astype(np.float32),
        healthy_labels=healthy_labels,
        healthy_subject_ids=np.array(healthy_subject),
        survivor_data=survivor_data.astype(np.float32),
        survivor_labels=survivor_labels,
        survivor_subject_ids=np.array(survivor_subject),
    )

    splits = [{'subject_id': s, 'cohort': s[0], 'split': 'train_val'} for s in train_val_subjects]
    splits += [{'subject_id': s, 'cohort': s[0], 'split': 'test'} for s in test_subjects]
    pd.DataFrame(splits).to_csv(os.path.join(out_dir, 'split_manifest.csv'), index=False)

    with open(os.path.join(out_dir, 'missing_joint_files.json'), 'w') as f:
        json.dump(missing_joint_files, f, indent=2)
