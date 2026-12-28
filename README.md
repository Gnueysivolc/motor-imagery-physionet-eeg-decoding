# Electrode selection for motor imagery EEG decoding

To find out how the number and location of electrode affects the result of binary classification of motor imagery of the 2 hands, I designed an experiment of using CSP-LDA classifier on the data on all 64 electrode, choosing only 9 around sensorimotor region, 9 around posterior reigon and random 9 electrodes. This experiment chose the classic open public dataset from physionet with 109 participants, wiht 3 session of motor imagery of left fist versus right fist movement, and 15 epochs per session, and the results are evaluated by both accuracy and ROC-AUC.

I trained a separate classifier for each participant and tested it on a recording run from the same person that the model had never seen. Across **104 participants and 4,680 trials**, the nine sensorimotor electrodes achieved a mean held-out ROC-AUC of **0.6166**, compared with **0.6117** for all 64. To investigate how would the electrode location influences classification performance, I compared nine anatomically selected sensorimotor electrodes against 100 randomly generated nine-electrode configurations. The sensorimotor configuration achieved a higher mean cross-run ROC-AUC (0.6166 vs. 0.5861, unadjusted p = 0.00527) in this exploratory analysis.

![Electrode configurations](figures/electrode_configuration.png)

## Why I tested electrode placement

For the first participant (S001), switching from 64 electrodes to nine improved cross-run ROC-AUC by 0.1845. Suspecting that 64 electrodes would cause overfitting, I set S001 aside to check whether that result held for other participants. The average gain fell to 0.0050.

Switching from 64 electrodes to nine changed both the number of inputs and the scalp regions covered. To examine placement separately, I compared the same nine sensorimotor electrodes with other sets of nine, keeping the number of features fixed.

## Results on unseen recording runs

All four layouts below use four common spatial pattern (CSP) components and linear discriminant analysis (LDA). Each row reports the mean across participants.

| Electrode layout | Training ROC-AUC | Test ROC-AUC | Test accuracy |
|---|---:|---:|---:|
| Full 64 | 0.9846 | 0.6117 | 56.92% |
| Motor 9 | 0.9075 | 0.6166 | 58.87% |
| Posterior 9 | 0.9051 | 0.5849 | 55.77% |
| Random 9, average of 100 layouts | 0.8906 | 0.5861 | 55.64% |

![Classification results](figures/results.png)

**Original comparison.** Motor 9 scored higher than Full 64 for 58 participants, lower for 45 and tied for one. The mean paired ROC-AUC difference was +0.0050. The interval allows for both a loss and a gain. The study did not establish that the two layouts are equivalent.

**Exploratory follow-up.** Motor 9 exceeded the random mean for 63 participants and fell below it for 41. The mean paired difference was +0.0306 ROC-AUC. The comparison with Posterior 9 was less conclusive. I developed these follow-up questions after reviewing results from the same participants.

**Training versus testing.** Full 64 fit the training data more closely than Motor 9. That advantage disappeared on held-out runs. In a separate comparison using two CSP components throughout, increasing the channel count from 3 to 9, 15, 21 and 64 steadily increased training ROC-AUC. Test ROC-AUC was 0.5970, 0.6150, 0.6086, 0.6097 and 0.6090, respectively.

**Regularization.** I also compared covariance shrinkage in CSP, automatic shrinkage in LDA, and both changes together with Motor 9. These techniques reduce the influence of potentially unreliable covariance estimates obtained from limited training data. However, neither approach produced a clear improvement in cross-run classification performance.

## How the evaluation worked

For each participant, the classifier learned from 30 trials and predicted the imagined hand for 15 trials from the remaining run.

| Fold | Training runs | Test run |
|---|---|---|
| 1 | 08 and 12 | 04 |
| 2 | 04 and 12 | 08 |
| 3 | 04 and 08 | 12 |

Each trial appeared in the test set once per configuration. I averaged the three fold scores for each participant, then averaged across participants. The paired tests used **104 participant differences**. Each model learned exclusively from the person it was evaluated on.

## Analysis settings

1. **Recordings.** Use runs 04, 08 and 12 from the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/). In these runs, T1 and T2 represent imagined left and right fist movements. Exclude T0 rest periods from classification.
2. **Eligibility.** Of 109 participants, S088, S092 and S100 had 128 Hz recordings, and S104 had a cue too short for the analysis window. S001 was used for development. Each remaining participant contributed 45 trials. No exclusions depended on classification scores.
3. **Preprocessing.** Filter each continuous run separately at 8–30 Hz in MNE-Python. Extract 2.0–3.5 seconds after cue onset, including both endpoints (241 samples at 160 Hz). Keep the original reference. The analysis used no baseline subtraction, ICA or additional artifact rejection.
4. **Electrodes.** Motor 9 uses FC3, FCz, FC4, C3, Cz, C4, CP3, CPz and CP4. Posterior 9 uses PO7, PO3, POz, PO4, PO8, O1, Oz, O2 and Iz. The random comparison uses 100 distinct layouts sampled with NumPy seed 42, each containing nine unique channels from all 64. Every participant uses the same layouts. Average the scores across layouts for each participant.
5. **Model.** Fit CSP and LDA inside each training fold using a scikit-learn pipeline. For the main comparison, use four CSP log-power features, no covariance regularization or trace normalization, and LDA with the SVD solver. Keep the same splits across configurations.
6. **Inference.** Compare participant scores with two-sided paired t-tests. Compute pointwise 95% bootstrap intervals by resampling participants 10,000 times with seed 42.

## Conclusion and scope

For this dataset, the selected sensorimotor layout performed better on average than a random set of nine electrodes. Its advantage varied considerably between people. The full recording offered no clear average improvement on held-out runs.

The analysis used offline recordings from one session per person. It leaves open whether a model can transfer to another person or another day. Selecting nine channels from a 64-channel recording also leaves the performance of a physical nine-electrode headset untested.

## My contribution and AI assistance

I worked through the initial EEG preprocessing, epoching and single-participant CSP–LDA classification in Python-MNE and numpy. Codex wrote code to expand the initial single participant pipeline to all participant and the evaluating and statistic figures.
