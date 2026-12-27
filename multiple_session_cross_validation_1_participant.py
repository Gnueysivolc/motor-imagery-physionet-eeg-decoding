import mne
import numpy as np
from mne.datasets import eegbci
from functions import preprocess, CSP_LDA_pipeline


data_path = "all_100_subject_trial"
subject = "S001"
files = ["S001R04.edf", "S001R08.edf", "S001R12.edf"]

epochs_list = []
groups = []


# loop through all sessions, create epochs for eahc of the sessions
for i, file in enumerate(files):

    epochs = preprocess(subject, file)

    epochs_list.append(epochs)
    groups.extend([i] * len(epochs))

# combine epochs
epochs_combined = mne.concatenate_epochs(epochs_list)
print(epochs_combined)
print(epochs_combined.get_data().shape)
print("groups:", groups)


X = epochs_combined.get_data()
y = epochs_combined.events[:, -1]
groups = np.array(groups)




scores = CSP_LDA_pipeline(X, y, groups=groups)


print("train accuracy:", scores["train_accuracy"])
print("train roc auc:", scores["train_roc_auc"])

    
print("test accuracy:", scores["test_accuracy"])
print("test roc auc:", scores["test_roc_auc"])

print("Mean accuracy:", np.mean(scores["test_accuracy"]))
print("Mean ROC-AUC:", np.mean(scores["test_roc_auc"]))
