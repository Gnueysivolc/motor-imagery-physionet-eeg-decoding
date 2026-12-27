import mne
import numpy as np
from mne.datasets import eegbci

from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_validate, LeaveOneGroupOut




def preprocess(
        subject: str,
        file:str,
        data_path: str = "all_100_subject_trial",
        l_freq: int = 8,
        h_freq: int = 30,
    ) -> mne.Epochs:

    """Preprocess one PhysioNet left/right motor imagery run."""


# read in the raw edf file
    raw_path = data_path + "/" + subject + "/" + file
    raw = mne.io.read_raw_edf(raw_path, preload=True)

# standardize the channel names
    eegbci.standardize(raw)

    print("raw eeg data info:", raw.info)
    print("raw eeg data annotations:",raw.annotations)


# apply a montage, internation 10-10 system is used according to the physionet website
    raw.set_montage("fsaverage_1005")


# get event and event ids
    events, event_id = mne.events_from_annotations(raw, event_id={"T1": 2, "T2": 3},
)
    print("event ids:", event_id)
    print("first 5 events:\n", events[:5])


# to exclude the resting event later since CSP + LDA distinguish left from right directly without need of resting state
    imagery_id = {
            "left_fist": 2,
            "right_fist": 3
            }
    
    print("event ids:", event_id)



# band pass filter from 8 to 30 Hz
    raw.filter(l_freq=l_freq, h_freq=h_freq)



# epoching
# not rejecting higher than threshold and baseline = None since too little sample and varience won't change
# as the baseline change, and already applied bandpass filter
    epochs = mne.Epochs(
            raw,
            events,
            event_id = imagery_id,
            tmin=2,
            tmax=3.5,
            baseline=None,
            preload=True,
            )

    return epochs



def CSP_LDA_pipeline(
    X,
    y,
    cv=LeaveOneGroupOut(),
    groups=None,
    ):
    """Construct a CSP + LDA classification pipeline."""

    cv = LeaveOneGroupOut()

    clf = make_pipeline(
            CSP(n_components=4, log=True),
            LinearDiscriminantAnalysis()
        )

    scores = cross_validate(
            clf,
            X,
            y,
            groups=groups,
            cv=cv,
            scoring=["accuracy", "roc_auc"],
            return_train_score=True
            )

    return scores






