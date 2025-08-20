# Sensor/feature data

sensor_data.zip

This data set contains synchronized multi-sensory recordings of infant spontaneous movements obtained from three sensor modalities: RGB video camera (VID), pressure sensing mat (MAT), and six inertial measurement units (IMUs). NOTE that due to data privacy issues, we do not provide videos but extracted body key points (see section Skeleton data). Data was synchronized using time stamps for each sensor modality. Data were then aligned (synchronized) based on these time stamps.


## Skeleton data (UMGDatensatz_slicesselected_vitpose_fm):

This data set consists of 1784 files containing skeleton data (5s long, sampling rate 50 Hz) obtained from 45 infants (23 females). File names contain infant ID number, e.g., idxp115 corresponds to ID 115, age of the infant in days at the recording, e.g., 00028d correspond to 28 days, frame numbers of the video recording, and labels, e.g., label_0 corresponds to the absence of fidgety movements (class FM-) and label_1 corresponds to the presence of fidgety movements (class FM+).

Data recording procedure followed the GMA guidelines. For video recordings, we used a standard HD camcorder mounted on an aluminium-frame affixed to the cot. The HD camcorder had a resolution of 1920×1080 pixels, and a frame rate of 50 frames per second. We extracted 17 body key points using pose estimation framework ViTPose [Xu, Y., Zhang, J., Zhang, Q. & Tao, D. ViTPose: Simple vision transformer baselines for human pose estimation. Advances in Neural Information Processing Systems 35, 38571–38584 (2022).]. In total ViTPose uses 17 key points organized in the following order: 1: Nose, 2: left eye, 3: right eye, 4: left ear, 5: right ear, 6: left shoulder, 7: right shoulder, 8: left elbow, 9: right elbow, 10: left wrist, 11: right wrist, 12: left hip, 13: right hip, 14: left knee, 15: right knee, 16: left ankle, 17: right ankle.
	
Each file contains 250 rows (which corresponds to 5s recording at 50 Hz) where each row contains 34 columns corresponding to the x and y coordinates of the 17 body key points: keypoint_1_x, keypoint_1_y, ..., keypoint_17_x, keypoint_17_y.


## Pressure mat data (UMGDatensatz_slicesselected_mat_fm):

This data set consists of 1776 files containing pressure map data (5s long, sampling rate 100 Hz) obtained from 45 infants. File names contain infant ID number, e.g., idxp115 corresponds to ID 115, age of the infant in days at the recording, e.g., 00028d correspond to 28 days, frame numbers of the video recording, corresponding frame numbers of the pressure mat recording, and labels, e.g., label_0 corresponds to the absence of fidgety movements (class FM-) and label_1 corresponds to the presence of fidgety movements (class FM+).

The pressure data was acquired using a Conformat pressure sensing mat (Tekscan, Inc., South Boston, Massachusetts, USA). The mat was laid on the mattress, covered by a standard cotton sheet. During a laboratory assessment, the infant was placed in supine on the mat by the parent. The Conformat contains 1024 pressure sensors arranged in a 32 x 32 grid array on an area of 471.4 x 471.4 mm2, producing pressure image frames (8 Bit, 32 x 32 pixels, sampling rate 100 Hz).

Each file contains 500 rows (which corresponds to 5s recording at 100 Hz) where each row contains 1024 (32 x 32) pressure sensor values.


## IMU data (UMGDatensatz_slicesselected_imu_fm):

This data set consists of 1683 files containing IMU data (5s long, sampling rate 60 Hz) obtained from 45 infants. File names contain infant ID number, e.g., idxp115 corresponds to ID 115, age of the infant in days at the recording, e.g., 00028d correspond to 28 days, frame numbers of the video recording, corresponding frame numbers of the IMU recording, and labels, e.g., label_0 corresponds to the absence of fidgety movements (class FM-) and label_1 corresponds to the presence of fidgety movements (class FM+).

To capture infant motion using wearable sensors, six wireless Xsense MTw Awinda IMUs were applied. Each IMU sensor contains a 3-axis accelerometer, a 3-axis gyrometer, and a 3-axis magnetometer, which measure linear acceleration, angular velocity and magnetic field in X, Y, Z directions, and orientation roll, pitch, yaw (sampling rate 60 Hz). Four IMU sensors were each fed into a designated pocket of a customized body-suit and attached to the infant’s shoulders and the outsides of the hips to assess proximal movement features. For each session, a body-suit in appropriate size for the infant was worn. The other two IMUs were each put into a sock and attached to the soles of the infant’s feet for distal features in the lower extremities. 

Each file contains 300 rows (which corresponds to 5s recording at 60 Hz) where each row contains 72 columns which correspond to accelerations (acc), angular velocities (gyr), magnetic field (mag), and orientation (roll/pitch/yaw) obtained from six IMU sensors: acc_1_x, acc_1_y, acc_1_z, gyr_1_x, gyr_1_y, gyr_1_z, mag_1_x, mag_1_y, mag_1_z, roll_1, pitch_1, yaw_1, ..., acc_6_x, acc_6_y, acc_6_z, gyr_6_x, gyr_6_y, gyr_6_z, mag_6_x, mag_6_y, mag_6_z, roll_6, pitch_6, yaw_6. NOTE that magnetic field and orientation data were not used in this study (only acceleration and angular velocity).



# Training/test data

data.zip

This data set contains inputs and outputs for each sensor modality which were used as inputs to train and test convolutional neural networks. The data is split into one data-split for the hyperparameter tuning ('input_..._hyperpar.txt'), and nine data-splits for the 9-fold cross-validation each containing inputs for training ('input_..._train.txt') and testing ('input_..._test.txt'), and corresponding outputs for training ('output_..._train.txt') and testing ('output_..._test.txt'). NOTE that hyperparameter tuning dataset does not have test set.

Input files contain feature values for each sensor modality as explained below. Output files contain ground truth labels: 0 for the absence of fidgety movements (FM-) and 1 for the presence of fidgety movements (FM+).

This data set also includes sample_list_*.txt files which store lists of corresponding  sensor data files (see section Sensor data above) from which features were extracted, and random_indices_*.txt files which store random indices which were used to shuffle data for training.   


## Skeleton features (data_vitpose_hyperpar/data_vitpose_9fold):

This data contains preprocessed skeleton features (after outlier detection, smoothing, rotation, scaling; please refer to the paper for more details). Each input file contains N (number of samples) rows and 7500 columns (250 frames x 30 features). Features are: keypoint_1_x, keypoint_1_y, ..., keypoint_15_x, keypoint_15_y. NOTE that we excluded ear key points.


## Centered skeleton features (data_vitpose_kpc_hyperpar/data_vitpose_kpc_9fold):

The structure of this data is the same as of Skeleton features except that values of each key point were centered with respect to the mean of this key point values, i.e., KP(i,j) <- KP(i,j) - mean[KP(i,j)], where i = 1, ..., 250 is the number of frames, and j = 1, ..., 30 is the number of features. NOTE that for movement classification experiments we used centered skeleton features.


## Pressure mat features (data_mat_hyperpar/data_mat_9fold):

This data contains center of pressure features for the top (x_top, y_top, p_top), and the bottom areas of the pressure mat image frames (x_bottom, y_bottom, p_bottom). These features were extracted from the pressure map data (see section Pressure mat data above). Each input file contains N (number of samples) rows and 3000 columns (500 frames x 6 features). Features are: x_top, y_top, p_top, x_bottom, y_bottom, p_bottom (please refer to the paper for more details). 


## IMU features (data_imu_hyperpar/data_imu_9fold):

This data contains smoothed and centered IMU sensor values. Each input file contains N (number of samples) rows and 10800 columns (300 frames x 36 features). Features are: acc_1_x, acc_1_y, acc_1_z, gyr_1_x, gyr_1_y, gyr_1_z, ..., acc_6_x, acc_6_y, acc_6_z, gyr_6_x, gyr_6_y, gyr_6_z (please refer to the paper for more details).


## MATLAB scripts:

MATLAB scripts were used to extract features from sensor data (see section Sensor data above) and generate data for training and testing neural networks. These scripts were tested on Windows OS with MATLAB R2019b. Alternatively, GNU Octave (https://octave.org/) could be used to run MATLAB scripts.



# Source code

src.zip

This ZIP file contains PYTHON scripts to tune, train and evaluate (test) classification models. NOTE: You may need to adjust data paths in the scripts depending on where data files will be stored on your PC. These scripts were tested on Linux OS with TensorFlow 2.10.1, Keras 2.10.0, Python 3.7.6, and Numpy 1.21.6.


## Hyperparameter tuning

Files *_hyperpar_tuning.py are used to tune models using Bayes optimizer, whereas files *hyperpar_tuning_grid.py are used to fine-tune models using grid search. The results of these procedures will be saved in automatically generated folders.


## Model training:

Files *_conv_best_model_9fold.py are used to train the models. Each classification model is trained on nine data-folds as described above (see section Training/test data). For each data-fold, models are trained 20 times and the best model (with the best [minimal] validation score) is saved in *.HF5 file. The classification results for each fold will be saved in *.TXT files where each file contains 20 rows which corresponds to 20 training repetitions and 3 columns which correspond to the validation score, accuracy on the validation set, and accuracy on the test set.


## Model evaluation (testing):

Files evaluate_model_conv_*.py are used for the evaluation and testing of trained classification models (see section Model training above). 

These scripts use trained models which can be found in the results_9fold_grid.zip file and test data which are in the data.zip file. Models will be evaluated on the nine data-folds and classification performance measures will be printed out for each fold: TP (true positives), TN (true negatives), FP (false positives), FN (false negatives), Sens (sensitivity), Spec (specificity), Acc (accuracy), BAC (balanced accuracy). Model predictions will be saved in *.TXT files which store network output values for each fold. There are 10 rows in each file which correspond to the outputs of the ten learned models. Each row contains model outputs for each test sample. NOTE that outputs of the network are in the range [-inf, +inf], thus, to obtain class probabilities one needs to apply sigmoid transfer function.



# Results

Trained models can be found in the files results_9fold_grid.zip and results_9fold_manual.zip. Results for the comparison of the classification of all models can be found in the file class_results.zip. These files contain ReadMe.txt files, so please refer to these files for more details.


