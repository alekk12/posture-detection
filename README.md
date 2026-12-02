# posture-detection
Machine learning tools for posture detection

Example config - should be filled, especially in regards to memory on the currently used machine.

Best to run the steps up to feature generations on a machine that allows for multiple processes. Tuning, especially the full version, should be done on google colab to increase the optuna and fold tuning speed.

## Preprocessing
run.py or module src.run can be run with different preprocessing stages, for example with preprocess and features stages.

## Run
The code can be run in a full mode with 5 folds, strtafied group k fold with an approach based on CP-SAT that makes sure the rare classes are present in every fold.
