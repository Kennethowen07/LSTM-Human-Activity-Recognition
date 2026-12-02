# Human Activity Recognition with LSTM

Kenneth Owen Gozali, 2802402590

Notebook in Google Colab, [open here](https://colab.research.google.com/drive/1o5ffgSjC32AaIds8LsftA1TDSLPFtOe8)

## 1. Introduction

A Long Short-Term Memory (LSTM) network is a type of Recurrent Neural Network (RNN) that reads a sequence one step at a time and keeps what it has learned so far in a cell state. Its gates decide what to forget, what to add, and what to output at every step so it can remember patterns over a long sequence and is much less affected by the vanishing gradient problem than a normal RNN.

This project uses an LSTM to recognize what a person is doing from the motion sensors in a smartphone. The model reads the raw sensor signals directly, without any hand-made features, and predicts one of six daily activities.

## 2. Case Description

Every smartphone has an accelerometer and a gyroscope that record how the phone moves many times every second. When the phone is attached to a person, these readings form a sequence that changes depending on what the person is doing. Walking makes a repeating up and down pattern, while sitting gives an almost flat signal.

The task is to look at 2.56 seconds of sensor readings and tell which of six activities the person is doing, walking, walking upstairs, walking downstairs, sitting, standing, or laying. This is the kind of feature used in fitness trackers and health monitoring apps.

An LSTM fits this case because one reading from the sensor is not enough to know the activity. The activity can only be seen from how the signal changes over time, for example the rhythm of the steps when someone is walking.

## 3. Data Description

The data is the [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) dataset. It was recorded from 30 volunteers aged 19 to 48 with a smartphone attached to their waist. The sensors were sampled at 50 Hz and the signals were cut into windows of 2.56 seconds with 50% overlap so every sample is a sequence of 128 time steps.

Each time step has 9 signals.

| Signal | Axes | Meaning |
|---|---|---|
| body_acc | x, y, z | acceleration from the body movement only |
| body_gyro | x, y, z | rotation speed of the phone |
| total_acc | x, y, z | acceleration including gravity |

The dataset is already split by volunteer, 21 people for training and 9 different people for testing so the test set shows how well the model works on people it has never seen.

| Activity | Train | Test |
|---|---|---|
| Walking | 1,226 | 496 |
| Walking upstairs | 1,073 | 471 |
| Walking downstairs | 986 | 420 |
| Sitting | 1,286 | 491 |
| Standing | 1,374 | 532 |
| Laying | 1,407 | 537 |
| Total | 7,352 | 2,947 |

The classes are fairly balanced, the smallest class still has about 70% of the samples of the biggest one so no resampling is needed.

![Class distribution](https://github.com/user-attachments/assets/56587272-300f-4fce-8f71-afd32fb0ca84)

The walking activities move in a repeating rhythm while sitting, standing, and laying are almost flat.

![Signal examples](https://github.com/user-attachments/assets/9fef7e53-1d52-4b9d-b2ae-275ca9609b25)

The movement inside each window confirms this for all samples. The median movement of the walking activities is between 0.12 and 0.21 g, while the three static activities are around 0.005 g, more than 20 times smaller.

![Movement per activity](https://github.com/user-attachments/assets/c7cd4098-11e6-48d9-8e89-b864b766d5de)

The static activities barely move so the body acceleration alone cannot separate them. The total acceleration includes gravity which shows how the phone is tilted. Laying is easy to spot because the phone turns sideways and gravity moves away from the x axis. Sitting and standing only differ by a small tilt on the y axis and still overlap so this pair was expected to be the hardest for the model before training.

![Gravity for static activities](https://github.com/user-attachments/assets/f39116fb-1559-4f7a-9c7f-f17105b00110)

## 4. Performance Analysis

### Training

The model was trained for up to 60 epochs with early stopping on the validation loss. The validation set is 4 of the 21 training volunteers instead of random windows because the windows overlap by 50% and a random split would put almost the same window in both sets.

Training stopped at epoch 16 and the weights from epoch 6 were restored, with 92.7% validation accuracy. Training accuracy kept going up to about 96% while validation stayed around 92% so the model does not overfit badly. The validation curve is bumpy because it only has 4 people, for example at epoch 8 the validation accuracy dropped to 76.5% before going back up.

![Training curves](https://github.com/user-attachments/assets/0aed9677-dc6c-4cc4-822b-3c41c092c1e0)

### Test result

The model reaches 91.0% accuracy on the 9 unseen people. Always guessing the biggest class would only give 18.2%, and the test accuracy is only 1.6 points below the validation accuracy so the result holds up on new people.

| Activity | Precision | Recall | F1-score |
|---|---|---|---|
| Walking | 0.955 | 0.944 | 0.949 |
| Walking upstairs | 0.979 | 0.881 | 0.927 |
| Walking downstairs | 0.882 | 0.979 | 0.928 |
| Sitting | 0.818 | 0.831 | 0.824 |
| Standing | 0.844 | 0.835 | 0.839 |
| Laying | 0.991 | 1.000 | 0.995 |
| Macro average | 0.911 | 0.911 | 0.911 |

Laying is almost perfect because it has a clearly different tilt. The three walking activities have F1-scores between 0.93 and 0.95. Sitting and standing are the weakest with 0.82 and 0.84.

### Error analysis

![Confusion matrix](https://github.com/user-attachments/assets/f2ac5fe2-687d-4ea4-b543-a430ffd66872)

The model made 264 wrong predictions out of 2,947. Sitting and standing are mixed up 162 times, 74 sitting windows were predicted as standing and 88 standing windows were predicted as sitting. Together this is about 61% of all mistakes. This matches the data exploration, both activities barely move and the phone at the waist only tilts a little between them. The second biggest mistake is walking upstairs predicted as walking downstairs, 37 times. This is probably because both have a similar step rhythm and the main difference is how hard each step lands.

### Conclusion

The LSTM is reliable for telling moving from not moving and for detecting laying so it could already be used to count active time in a day. It is not ready yet for a case that needs to separate sitting from standing because this pair causes 61% of all errors. A bigger model or longer training probably would not fix this because the training accuracy is already higher than the validation accuracy and the two signals are almost the same. The data needs more posture information, for example a second sensor on the thigh where sitting and standing give very different angles.

## 5. Coding

The full code is in [LSTM_Human_Activity_Recognition.ipynb](LSTM_Human_Activity_Recognition.ipynb). It runs in Google Colab without any setup, the dataset is downloaded inside the notebook. One full run takes about 5 minutes on a CPU runtime.

The main libraries are TensorFlow (Keras), NumPy, pandas, scikit-learn, Matplotlib, and seaborn.

### Loading the data

The dataset is downloaded from the UCI repository and unzipped.

```python
!wget -q "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip" -O har.zip
!unzip -q -o har.zip
!unzip -q -o "UCI HAR Dataset.zip"
```

The 9 signal files are stacked into one array with the shape (samples, 128, 9). The labels go from 1 to 6 in the files so they are shifted to 0 to 5.

```python
base = "UCI HAR Dataset"
signals = ["body_acc_x", "body_acc_y", "body_acc_z",
           "body_gyro_x", "body_gyro_y", "body_gyro_z",
           "total_acc_x", "total_acc_y", "total_acc_z"]

def load_split(split):
    X = np.stack([np.loadtxt(f"{base}/{split}/Inertial Signals/{s}_{split}.txt") for s in signals], axis=-1)
    y = np.loadtxt(f"{base}/{split}/y_{split}.txt").astype(int) - 1
    subjects = np.loadtxt(f"{base}/{split}/subject_{split}.txt").astype(int)
    return X, y, subjects
```

### Preparing the data

Volunteers 27 to 30 become the validation set. Every signal is standardized with the mean and standard deviation of the training data only so no information from the validation or test set leaks into training.

```python
val_people = np.unique(sub_train)[-4:]
is_val = np.isin(sub_train, val_people)

X_tr, y_tr = X_train[~is_val], y_train[~is_val]
X_val, y_val = X_train[is_val], y_train[is_val]

mean = X_tr.mean(axis=(0, 1))
std = X_tr.std(axis=(0, 1))

X_tr = (X_tr - mean) / std
X_val = (X_val - mean) / std
X_te = (X_test - mean) / std
```

### Building the model

Two LSTM layers with 64 units are stacked. The first layer returns its hidden state at every time step so the second layer can read the full sequence, and the second layer only returns its last hidden state. Dropout of 30% reduces overfitting, and the softmax layer gives a probability for each of the six activities. The loss is multi-class cross entropy, written as sparse categorical cross entropy in Keras because the labels are numbers. The model has 54,246 parameters.

```python
keras.utils.set_random_seed(42)

model = keras.Sequential([
    layers.Input(shape=(128, 9)),
    layers.LSTM(64, return_sequences=True),
    layers.LSTM(64),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dense(6, activation="softmax")
])

model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
```

### Training

Early stopping ends training when the validation loss does not improve for 10 epochs and brings back the best weights.

```python
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

history = model.fit(X_tr, y_tr,
                    validation_data=(X_val, y_val),
                    epochs=60,
                    batch_size=64,
                    callbacks=[early_stop],
                    verbose=2)
```

### Evaluation

The model is evaluated on the test set with accuracy, a classification report, and a confusion matrix.

```python
y_prob = model.predict(X_te, verbose=0)
y_pred = y_prob.argmax(axis=1)

test_loss, test_acc = model.evaluate(X_te, y_test, verbose=0)
print(classification_report(y_test, y_pred, target_names=activities, digits=3))

cm = confusion_matrix(y_test, y_pred)
```
