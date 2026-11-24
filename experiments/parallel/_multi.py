import numpy as np
import pandas as pd
import os
from scipy.stats import skew, kurtosis
from itertools import combinations
from scipy.fft import fft, rfft
from scipy.stats import entropy
import pyarrow as pa
import pyarrow.parquet as pq
import time


def o_correlate_robust_mod(data, prefix):
    try:
        if data.shape[1] < 2:
            raise ValueError("DataFrame must contain at least two columns for correlation calculation.")
        corr_matrix = data.corr()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        correlations = upper.stack().reset_index()
        correlations.columns = ['column1', 'column2', 'correlation']
        correlations['correlation'] = correlations['correlation'].astype(float)
        if correlations.empty:
            raise ValueError("No valid correlations could be calculated.")
        num_columns = len(data.columns)
        num_combinations = int(num_columns * (num_columns - 1) / 2)
        flattened = np.empty(num_combinations)
        flattened[:] = np.nan

        for i, (col1, col2) in enumerate(combinations(data.columns, 2)):
            filtered_idx = correlations[(correlations['column1'] == col1) &
                                        (correlations['column2'] == col2)].index
            if filtered_idx.empty:
                raise ValueError(f"No correlation found for the pair: {col1}, {col2}")

            idx = i if len(data.columns) == 2 else filtered_idx[0]
            flattened[idx] = correlations.loc[idx, 'correlation']
        return pd.DataFrame([flattened], columns=[f'{prefix}{x[0]}{x[1]}' for x in combinations(data.columns, 2)])
    except Exception as e:
        print(f"Error calculating correlation: {e}")
        return pd.DataFrame()

def o_motion_features_mod_extra(ds_t, start, end, dominant_position, complete=True):
    code_out = ds_t[['time_point', 'baby', 'position', 'study']].iloc[0].to_frame().T
    code_out['start'] = start
    code_out['end'] = end
    code_out['position'] = dominant_position
    ds_t = ds_t.drop(columns=['time_point', 'baby', 'position', 'times [s]', 'study'])
    ds_t = ds_t.drop(columns=[col for col in ds_t.columns if 'arm' in col])

    features = {}
    # Creating frequency features
    for col in ds_t.columns:
        x = ds_t[col].values
        x_prime = x - np.mean(x)
        N = len(x)
        f_transform = fft(x_prime)
        x_hat = np.abs(f_transform[:N//2+1])
        E = np.sum(x_hat ** 2)#spectral energy
        p = x_hat / np.sum(x_hat)
        H = -np.sum(p * np.log(p + 1e-12))/(np.log2(N/2 + 1e-12))#spectral entropy
        xi = np.arange(N//2+1)
        c = np.sum(xi * p)
        #delta = xi - c
        b = np.sqrt(np.sum((xi - c)**2 * p)) #bandwith ~ 0, changed
        pr = np.abs(rfft(x_prime))**2
        max_freq_index = np.argmax(x_hat)
        features[col + '_energy'] = E
        features[col + '_entropy'] = H
        features[col + '_centroid'] = c
        features[col + '_bandwidth'] = b
        features[col + '_peak_ratio'] = pr.max()/pr.sum()
        features[col + '_max_freq'] = max_freq_index
    freq_features = pd.DataFrame([features])
    freq_features.index = code_out.index

    summary_functions = {'MEAN': lambda x: np.mean(x), 'SD': lambda x: np.std(x), 'MED': lambda x: np.median(x), 'SKEW': lambda x: skew(x),
                            'KURT': lambda x: kurtosis(x), 'MIN': lambda x: np.min(x), 'MAX': lambda x: np.max(x),
                            'P25': lambda x: np.quantile(x, q=0.25), 'P75': lambda x: np.quantile(x, q=0.75)}

    mot_features = pd.DataFrame({stat + '_' + col: func(ds_t[col]) for stat, func in summary_functions.items() for col in ds_t.columns}, index=[0])
    mot_features.index = code_out.index

    if complete:
        diff_fx_axes = {'DIFF12': lambda x: pd.Series(np.mean(x.iloc[:, 0] - x.iloc[:, 1]), index=[0]),
                        'DIFF13': lambda x: pd.Series(np.mean(x.iloc[:, 0] - x.iloc[:, 2]), index=[0]),
                        'DIFF14': lambda x: pd.Series(np.mean(x.iloc[:, 0] - x.iloc[:, 3]), index=[0]),
                        'DIFF23': lambda x: pd.Series(np.mean(x.iloc[:, 1] - x.iloc[:, 2]), index=[0]),
                        'DIFF24': lambda x: pd.Series(np.mean(x.iloc[:, 1] - x.iloc[:, 3]), index=[0]),
                        'DIFF34': lambda x: pd.Series(np.mean(x.iloc[:, 2] - x.iloc[:, 3]), index=[0]),
                    }
        diff_fx_sensors = {'DIFF12': lambda x: pd.Series(np.mean(x.iloc[:, 0] - x.iloc[:, 1]), index=[0]),
                            'DIFF13': lambda x: pd.Series(np.mean(x.iloc[:, 0] - x.iloc[:, 2]), index=[0]),
                            'DIFF23': lambda x: pd.Series(np.mean(x.iloc[:, 1] - x.iloc[:, 2]), index=[0])
                        }

        sensor_features = {
            'AC_Acc_infanttrunkmid': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infanttrunkmid' in col and 'AC' in col and not any(s in col for s in ['module', 'variance'])]],
            'AC_Acc_infanttrunkleft': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infanttrunkleft' in col and 'AC' in col and not any(s in col for s in ['module', 'variance'])]],
            'AC_Acc_infantleftleg': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infantleftleg' in col and 'AC' in col and not any(s in col for s in ['module', 'variance'])]],
            'AC_Acc_infantrightleg': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infantrightleg' in col and 'AC' in col and not any(s in col for s in ['module', 'variance'])]],
            'DC_Acc_infanttrunkmid': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infanttrunkmid' in col and 'DC' in col and not any(s in col for s in ['module', 'variance'])]],
            'DC_Acc_infanttrunkleft': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infanttrunkleft' in col and 'DC' in col and not any(s in col for s in ['module', 'variance'])]],
            'DC_Acc_infantleftleg': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infantleftleg' in col and 'DC' in col and not any(s in col for s in ['module', 'variance'])]],
            'DC_Acc_infantrightleg': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infantrightleg' in col and 'DC' in col and not any(s in col for s in ['module', 'variance'])]],
            'Acc_infanttrunkmid': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infanttrunkmid' in col and not any(s in col for s in ['module', 'variance', 'AC', 'DC'])]],
            'Acc_infanttrunkleft': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infanttrunkleft' in col and not any(s in col for s in ['module', 'variance', 'AC', 'DC'])]],
            'Acc_infantleftleg': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infantleftleg' in col and not any(s in col for s in ['module', 'variance', 'AC', 'DC'])]],
            'Acc_infantrightleg': ds_t[[col for col in ds_t.columns if 'Acc' in col and 'infantrightleg' in col and not any(s in col for s in ['module', 'variance', 'AC', 'DC'])]],
            'Gyr_infanttrunkmid': ds_t[[col for col in ds_t.columns if 'Gyr' in col and 'infanttrunkmid' in col]],
            'Gyr_infanttrunkleft': ds_t[[col for col in ds_t.columns if 'Gyr' in col and 'infanttrunkleft' in col]],
            'Gyr_infantleftleg': ds_t[[col for col in ds_t.columns if 'Gyr' in col and 'infantleftleg' in col]],
            'Gyr_infantrightleg': ds_t[[col for col in ds_t.columns if 'Gyr' in col and 'infantrightleg' in col]],
            'Mag_infanttrunkmid': ds_t[[col for col in ds_t.columns if 'Mag' in col and 'infanttrunkmid' in col]],
            'Mag_infanttrunkleft': ds_t[[col for col in ds_t.columns if 'Mag' in col and 'infanttrunkleft' in col]],
            'Mag_infantleftleg': ds_t[[col for col in ds_t.columns if 'Mag' in col and 'infantleftleg' in col]],
            'Mag_infantrightleg': ds_t[[col for col in ds_t.columns if 'Mag' in col and 'infantrightleg' in col]]
            }

        sensor_sums = pd.DataFrame({key + '_SUM': float(value.sum(axis=0).mean()) for key, value in sensor_features.items()}, index=[0])
        sensor_abssums = pd.DataFrame({key + '_MAG': float(value.abs().sum(axis=0).mean()) for key, value in sensor_features.items()}, index=[0])

        sensor_corrs = pd.concat([o_correlate_robust_mod(data, f'CORR_{name}') for name, data in sensor_features.items()], axis=1)
        sensor_abscorrs = pd.concat([o_correlate_robust_mod(data.abs(), f'ABSCORR_{name}') for name, data in sensor_features.items()], axis=1)

        sensor_diffs = pd.concat({f"DIFF_{key}_{diff_key}": diff_func(value) for key, value in sensor_features.items() for diff_key, diff_func in diff_fx_sensors.items()}, axis=1)
        sensor_absdiffs = pd.concat({f"ABSDIFF_{key}_{diff_key}": diff_func(value.abs()) for key, value in sensor_features.items() for diff_key, diff_func in diff_fx_sensors.items()}, axis=1)

        cross_features = {'AC_XAcc': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_X' in col and 'AC' in col and not any(s in col for s in ['module', 'variance'])]),
                            'AC_YAcc': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_Y' in col and 'AC' in col and not any(s in col for s in ['module', 'variance'])]),
                            'AC_ZAcc': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_Z' in col and 'AC' in col and not any(s in col for s in ['module', 'variance'])]),
                            'DC_XAcc': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_X' in col and 'DC' in col and not any(s in col for s in ['module', 'variance'])]),
                            'DC_YAcc': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_Y' in col and 'DC' in col and not any(s in col for s in ['module', 'variance'])]),
                            'DC_ZAcc': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_Z' in col and 'DC' in col and not any(s in col for s in ['module', 'variance'])]),
                            'AC_Acc_module': ds_t.filter(items=[col for col in ds_t.columns if 'AC_Acc_module' in col]),
                            'DC_Acc_module': ds_t.filter(items=[col for col in ds_t.columns if 'DC_Acc_module' in col]),
                            'Acc_module': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_module' in col and not any(s in col for s in ['AC', 'DC'])]),
                            'roll': ds_t.filter(items=[col for col in ds_t.columns if 'roll' in col]),
                            'pitch': ds_t.filter(items=[col for col in ds_t.columns if 'pitch' in col]),
                            'XAcc': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_X' in col and not any(fs in col for fs in ['module', 'variance', 'AC', 'DC'])]),
                            'YAcc': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_Y' in col and not any(fs in col for fs in ['module', 'variance', 'AC', 'DC'])]),
                            'ZAcc': ds_t.filter(items=[col for col in ds_t.columns if 'Acc_Z' in col and not any(fs in col for fs in ['module', 'variance', 'AC', 'DC'])]),
                            'XGyr': ds_t.filter(like='Gyr_X'),
                            'YGyr': ds_t.filter(like='Gyr_Y'),
                            'ZGyr': ds_t.filter(like='Gyr_Z'),
                            'XMag': ds_t.filter(like='Mag_X'),
                            'YMag': ds_t.filter(like='Mag_Y'),
                            'ZMag': ds_t.filter(like='Mag_Z')}

        sums = pd.DataFrame({key + '_SUM': float(value.sum(axis=0).mean()) for key, value in cross_features.items()}, index=[0])
        abssums = pd.DataFrame({key + '_MAG': float(value.abs().sum(axis=0).mean()) for key, value in cross_features.items()}, index=[0])

        corrs = pd.concat([o_correlate_robust_mod(data, f'CORR_{name}') for name, data in cross_features.items()], axis=1)
        abscorrs = pd.concat([o_correlate_robust_mod(data.abs(), f'ABSCORR_{name}') for name, data in cross_features.items()], axis=1)

        diffs = pd.concat({f"DIFF_{key}_{diff_key}": diff_func(value)
                for key, value in cross_features.items()
                for diff_key, diff_func in diff_fx_axes.items()
                if max(map(int, diff_key[4:])) <= value.shape[1]}, axis=1)
        absdiffs = pd.concat({f"ABSDIFF_{key}_{diff_key}": diff_func(value.abs())
                for key, value in cross_features.items()
                for diff_key, diff_func in diff_fx_axes.items()
                if max(map(int, diff_key[4:])) <= value.shape[1]}, axis=1)

        result = pd.concat((pd.concat(
            [code_out, mot_features, freq_features], axis=1).reset_index(drop=True), pd.concat([sensor_sums, sensor_abssums, sensor_corrs, sensor_abscorrs, sensor_diffs,
                sensor_absdiffs, sums, abssums, corrs, abscorrs, diffs, absdiffs], axis=1).reset_index(drop=True)), axis=1)
        return result
    else:
        return pd.concat([code_out, freq_features], axis=1)
    
def o_ratio_checking_function(total_count, position_counts, full_counts):
    if total_count == 0 or position_counts.empty:
        return "", 0.0, {}
    full_counts.update((position_counts / total_count).to_dict())
    return position_counts.idxmax(), position_counts.max() / total_count, full_counts

def o_find_neighbour(value, df, colname):
    exact_match = df[df[colname] == value]
    if not exact_match.empty:
        return exact_match.index[0]
    else:
        lower_neighbour_idx = df[df[colname] < value][colname].idxmax()
        upper_neighbour_idx = df[df[colname] > value][colname].idxmin()
        low_diff = abs(value - df[colname][lower_neighbour_idx])
        up_diff = abs(value - df[colname][upper_neighbour_idx])
        return lower_neighbour_idx if low_diff < up_diff else upper_neighbour_idx



def frame_train_prep_extra(args):
    filename, input_dir, win_len_sec, min_smpl, hum_annot_pos, save_dir, min_ratio_dom_posit, frame_duration, dtypes = args
    name = filename.replace("_processed.csv", "").replace("_data.txt","")
    filepath = os.path.join(input_dir, filename)
    group = pd.read_csv(filepath, dtype=dtypes)
    if not group['position'].isin(hum_annot_pos).any():
        print(f"{name} empty")
        return
    pid = os.getpid()
    print(f"{name} start on {pid}\n")
    out_path = os.path.join(save_dir, f"{name}_train.parquet")
    buffer_size = 10000
    min_time = min(group['times [s]'])
    max_time = max(group['times [s]'])
    num_windows = int((max_time - min_time - win_len_sec) / frame_duration)
    dfs = []
    writer = None
    schema = None
    fcol = None
    # TO DO fix inefficient for loop, very slow
    try:
        for i in range(num_windows):
            window_start = min_time + (i * frame_duration)
            start_index = o_find_neighbour(window_start, group, 'times [s]')
            end_index = o_find_neighbour(window_start + win_len_sec, group, 'times [s]')
            df_slice = group.loc[start_index:end_index]
            total_count = df_slice.shape[0]
            position_counts = df_slice['position'].value_counts()
            dm, ratio, soft_labels = o_ratio_checking_function(total_count, position_counts, {c: 0 for c in fixed_hum_annot})
            if total_count > min_smpl and dm in hum_annot_pos:
                df = o_motion_features_mod_extra(df_slice, round(int(start_index)/(60*frame_duration))*frame_duration, round(int(end_index)/(60*frame_duration))*frame_duration, dm, True)
                if not df.empty:
                    df['position'] = dm
                    df['ratio'] = ratio
                    df.loc[0, soft_labels.keys()] = soft_labels.values()
                    if writer is None:
                        fcol = {
                            col: (
                                "int32" if str(dtype) == "int64"
                                else "float32" if str(dtype) == "float64"
                                else "string" if str(dtype) == "object"
                                else dtype
                            )
                            for col, dtype in df.dtypes.items()}
                        table = pa.Table.from_pandas(df.astype(fcol))
                        schema = table.schema
                        writer = pq.ParquetWriter(
                            out_path,
                            schema,
                            compression="snappy"
                        )
                        dfs.append(table)
                    else:
                        dfs.append(pa.Table.from_pandas(df.astype(fcol)))
                if len(dfs) == buffer_size:
                    print(f"write {buffer_size} chunk")
                    print(df.head(5))
                    writer.write_table(pa.concat_tables(dfs))
                    dfs = []
        if len(dfs)>0:
            print(f"write {buffer_size} chunk")
            writer.write_table(pa.concat_tables(dfs))
            dfs = []
    finally:
        if writer is not None:
            writer.close()
    return f"Finished {name} on PID {pid}"

from concurrent.futures import ProcessPoolExecutor

def frame_o_create_training_set_mod_no_arms_pll(input_dir,win_len_sec, min_smpl, hum_annot_pos, save_dir, min_ratio_dom_posit=0.75,workers=1,frame_duration=1/12):
    input_files = [name for name in os.listdir(input_dir) if name.endswith(".csv")]
    if len(input_files)<1:
        print("No input csv")
        return

    fcol = pd.read_csv(os.path.join(input_dir, input_files[0])).dtypes
    fcol = dict(fcol.replace(['object','int64','float64'],['string','int32','float32']))
    os.makedirs(save_dir, exist_ok=True)
    num_cores = os.cpu_count()

    with ProcessPoolExecutor(max_workers=workers) as exec:
        res = exec.map(frame_train_prep_extra, [(plik, input_dir, win_len_sec, min_smpl, hum_annot_pos, save_dir, min_ratio_dom_posit,frame_duration, fcol) for plik in input_files])
        for r in res:
          print(r)

# if __name__ == "__main__":
#   frame_o_create_training_set_mod_no_arms_pll(input_dir=input_dir,win_len_sec=2,min_smpl=120,min_ratio_dom_posit=0.5,
#                                                 hum_annot_pos=fixed_hum_annot,save_dir=output_dir,workers=12, frame_duration=0.25)    