#run differnt preprocessing options
from preprocessing_with_arms import preprocess_with_arms

fcol = ['Acc_X_infantleftarm', 'Acc_Y_infantleftarm', 'Acc_Z_infantleftarm',
       'Gyr_X_infantleftarm', 'Gyr_Y_infantleftarm', 'Gyr_Z_infantleftarm',
       'Mag_X_infantleftarm', 'Mag_Y_infantleftarm', 'Mag_Z_infantleftarm',
       'Acc_X_infantleftleg', 'Acc_Y_infantleftleg', 'Acc_Z_infantleftleg',
       'Gyr_X_infantleftleg', 'Gyr_Y_infantleftleg', 'Gyr_Z_infantleftleg',
       'Mag_X_infantleftleg', 'Mag_Y_infantleftleg', 'Mag_Z_infantleftleg',
       'Acc_X_infantrightarm', 'Acc_Y_infantrightarm', 'Acc_Z_infantrightarm',
       'Gyr_X_infantrightarm', 'Gyr_Y_infantrightarm', 'Gyr_Z_infantrightarm',
       'Mag_X_infantrightarm', 'Mag_Y_infantrightarm', 'Mag_Z_infantrightarm',
       'Acc_X_infantrightleg', 'Acc_Y_infantrightleg', 'Acc_Z_infantrightleg',
       'Gyr_X_infantrightleg', 'Gyr_Y_infantrightleg', 'Gyr_Z_infantrightleg',
       'Mag_X_infantrightleg', 'Mag_Y_infantrightleg', 'Mag_Z_infantrightleg',
       'Acc_X_infanttrunkmid', 'Acc_Y_infanttrunkmid', 'Acc_Z_infanttrunkmid',
       'Gyr_X_infanttrunkmid', 'Gyr_Y_infanttrunkmid', 'Gyr_Z_infanttrunkmid',
       'Mag_X_infanttrunkmid', 'Mag_Y_infanttrunkmid', 'Mag_Z_infanttrunkmid',
       'Acc_X_infanttrunkleft', 'Acc_Y_infanttrunkleft',
       'Acc_Z_infanttrunkleft', 'Gyr_X_infanttrunkleft',
       'Gyr_Y_infanttrunkleft', 'Gyr_Z_infanttrunkleft',
       'Mag_X_infanttrunkleft', 'Mag_Y_infanttrunkleft',
       'Mag_Z_infanttrunkleft', 'times [s]', 'DC_Acc_X_infantleftleg',
       'AC_Acc_X_infantleftleg', 'DC_Acc_Y_infantleftleg',
       'AC_Acc_Y_infantleftleg', 'DC_Acc_Z_infantleftleg',
       'AC_Acc_Z_infantleftleg', 'DC_Acc_X_infantrightleg',
       'AC_Acc_X_infantrightleg', 'DC_Acc_Y_infantrightleg',
       'AC_Acc_Y_infantrightleg', 'DC_Acc_Z_infantrightleg',
       'AC_Acc_Z_infantrightleg', 'DC_Acc_X_infanttrunkmid',
       'AC_Acc_X_infanttrunkmid', 'DC_Acc_Y_infanttrunkmid',
       'AC_Acc_Y_infanttrunkmid', 'DC_Acc_Z_infanttrunkmid',
       'AC_Acc_Z_infanttrunkmid', 'DC_Acc_X_infanttrunkleft',
       'AC_Acc_X_infanttrunkleft', 'DC_Acc_Y_infanttrunkleft',
       'AC_Acc_Y_infanttrunkleft', 'DC_Acc_Z_infanttrunkleft',
       'AC_Acc_Z_infanttrunkleft', 'Acc_module_infanttrunkmid',
       'DC_Acc_module_infanttrunkmid', 'AC_Acc_module_infanttrunkmid',
       'roll_infanttrunkmid', 'pitch_infanttrunkmid',
       'Acc_module_infanttrunkleft', 'DC_Acc_module_infanttrunkleft',
       'AC_Acc_module_infanttrunkleft', 'roll_infanttrunkleft',
       'pitch_infanttrunkleft', 'Acc_module_infantleftleg',
       'DC_Acc_module_infantleftleg', 'AC_Acc_module_infantleftleg',
       'roll_infantleftleg', 'pitch_infantleftleg',
       'Acc_module_infantrightleg', 'DC_Acc_module_infantrightleg',
       'AC_Acc_module_infantrightleg', 'roll_infantrightleg',
       'pitch_infantrightleg']
scol = ['baby', 'study', 'position']
dtypes = {c: 'float32' for c in fcol}
dtypes.update({'baby':'string', 'study':'string', 'position':'string', 'time_point':'int32'})

if __name__ == "__main__":
    preprocess_with_arms("data/raw/rattles","data/prep/rattles", dtypes=dtypes)
    preprocess_with_arms("data/raw/books","data/prep/books", dtypes=dtypes)