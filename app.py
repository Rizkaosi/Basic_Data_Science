import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler

# --- 1. Load the model and scaler ---
model_filename = 'gradient_boosting_regressor_model.pkl'
scaler_filename = 'standard_scaler.pkl'

try:
    with open(model_filename, 'rb') as file:
        loaded_model = pickle.load(file)
    st.success(f"Model {model_filename} berhasil dimuat.")
except FileNotFoundError:
    st.error(f"Error: File model '{model_filename}' tidak ditemukan. Pastikan file tersebut ada di direktori yang sama.")
    st.stop()
except Exception as e:
    st.error(f"Error saat memuat model: {e}")
    st.stop()

try:
    with open(scaler_filename, 'rb') as file:
        loaded_scaler = pickle.load(file)
    st.success(f"Scaler {scaler_filename} berhasil dimuat.")
except FileNotFoundError:
    st.error(f"Error: File scaler '{scaler_filename}' tidak ditemukan. Pastikan file tersebut ada di direktori yang sama.")
    st.stop()
except Exception as e:
    st.error(f"Error saat memuat scaler: {e}")
    st.stop()

# --- 2. Define preprocessing components (based on training data) ---
# These are derived from the training notebook's kernel state

# Peta untuk Jenis_Kelamin (dari notebook)
peta_JK = {'Pria': 'L', 'Laki-laki':'L', 'Wanita':'P'}

# List untuk Label Encoding dan One-Hot Encoding (dari notebook)
list_label_enc = ['Pendidikan', 'Jurusan']
list_one_hot = ['Jenis_Kelamin', 'Status_Bekerja']

# Unique values for LabelEncoder (derived from `df_bersih` and `x_train` from notebook)
# In a real app, these would ideally be saved during training or fetched from a config.
# For this context, we will hardcode based on the notebook's state.

# Pendidikan options based on df_bersih.Pendidikan.unique()
pendidikan_options = ['SMA', 'SMK', 'D3', 'S1']
# Jurusan options based on df_bersih.Jurusan.unique() after .str.lower()
jurusan_options = ['administrasi', 'teknik las', 'desain grafis', 'teknik listrik', 'otomotif']

# Ensure one-hot encoded columns match the training data's columns exactly
training_one_hot_cols = ['Jenis_Kelamin_L', 'Jenis_Kelamin_P', 'Status_Bekerja_Belum Bekerja', 'Status_Bekerja_Sudah Bekerja']

# --- 3. Streamlit Application Interface ---
st.title('Prediksi Gaji Pertama Lulusan Pelatihan Vokasi')
st.write('Aplikasi ini memprediksi estimasi gaji pertama berdasarkan data peserta pelatihan.')

# Input fields
st.sidebar.header('Input Data Peserta')

jenis_kelamin_raw = st.sidebar.selectbox('Jenis Kelamin', ['Laki-laki', 'Pria', 'Wanita', 'L', 'P'])
usia = st.sidebar.number_input('Usia', min_value=18, max_value=60, value=25)
pendidikan_raw = st.sidebar.selectbox('Pendidikan', pendidikan_options)
jurusan_raw = st.sidebar.selectbox('Jurusan', ['Otomotif', 'Desain Grafis', 'Teknik Las', 'Teknik Listrik', 'Administrasi'])
durasi_jam = st.sidebar.number_input('Durasi Jam Pelatihan', min_value=1, max_value=100, value=50)
nilai_ujian = st.sidebar.number_input('Nilai Ujian', min_value=0.0, max_value=100.0, value=75.0, step=0.1)
status_bekerja_raw = st.sidebar.selectbox('Status Bekerja', ['Belum Bekerja', 'Sudah Bekerja'])

# --- 4. Preprocess User Input ---
if st.sidebar.button('Prediksi Gaji'):
    # Create a DataFrame from user input
    new_data_raw = {
        'Jenis_Kelamin': [jenis_kelamin_raw],
        'Usia': [float(usia)],
        'Pendidikan': [pendidikan_raw],
        'Jurusan': [jurusan_raw],
        'Durasi_Jam': [int(durasi_jam)],
        'Nilai_Ujian': [float(nilai_ujian)],
        'Status_Bekerja': [status_bekerja_raw]
    }
    new_df = pd.DataFrame(new_data_raw)

    # Preprocessing steps (matching training pipeline)
    # A. Preprocessing categorical features

    # 1. Standardize 'Jenis_Kelamin'
    new_df['Jenis_Kelamin'] = new_df['Jenis_Kelamin'].replace(peta_JK)

    # 2. Convert 'Jurusan' to lowercase
    new_df['Jurusan'] = new_df['Jurusan'].str.lower()

    # 3. Label Encoding for 'Pendidikan' and 'Jurusan'
    df_label_new = pd.DataFrame(index=new_df.index)
    for col in list_label_enc:
        le = LabelEncoder()
        # Fit on all possible options to ensure consistency
        if col == 'Pendidikan':
            le.fit(pendidikan_options)
        elif col == 'Jurusan':
            le.fit(jurusan_options)
        df_label_new[col] = le.transform(new_df[col])

    # 4. One-Hot Encoding for 'Jenis_Kelamin' and 'Status_Bekerja'
    df_one_hot_new = pd.get_dummies(new_df[list_one_hot], prefix=list_one_hot)
    df_one_hot_new = df_one_hot_new.astype(int)

    # Reindex to ensure all expected one-hot columns are present (and in order)
    df_one_hot_new = df_one_hot_new.reindex(columns=training_one_hot_cols, fill_value=0)

    # B. Get numerical features
    kolom_numerik_input = ['Usia', 'Durasi_Jam', 'Nilai_Ujian']
    df_numerik_raw = new_df[kolom_numerik_input].copy()

    # C. Combine all preprocessed (but unscaled numerical) parts
    # Order of columns must match x_train. This is crucial.
    # Based on x_train.columns from notebook: ['Pendidikan', 'Jurusan', 'Jenis_Kelamin_L', 'Jenis_Kelamin_P', 'Status_Bekerja_Belum Bekerja', 'Status_Bekerja_Sudah Bekerja', 'Usia', 'Durasi_Jam', 'Nilai_Ujian']
    X_new_combined_features = pd.concat([
        df_label_new[['Pendidikan', 'Jurusan']], # Ensure order
        df_one_hot_new[training_one_hot_cols], # Ensure order
        df_numerik_raw[['Usia', 'Durasi_Jam', 'Nilai_Ujian']] # Ensure order
    ], axis=1)

    # Apply the loaded scaler
    X_new_preprocessed_scaled = loaded_scaler.transform(X_new_combined_features)

    # Convert back to DataFrame for consistency, though model might accept array
    X_new_preprocessed = pd.DataFrame(X_new_preprocessed_scaled, columns=['Pendidikan', 'Jurusan', 'Jenis_Kelamin_L', 'Jenis_Kelamin_P', 'Status_Bekerja_Belum Bekerja', 'Status_Bekerja_Sudah Bekerja', 'Usia', 'Durasi_Jam', 'Nilai_Ujian'])

    # --- 5. Make Prediction ---
    prediction = loaded_model.predict(X_new_preprocessed)

    st.subheader('Hasil Prediksi Gaji Pertama')
    st.metric(label="Gaji Pertama (Juta Rupiah)", value=f"Rp {prediction[0]:,.2f}")

    st.write("Catatan: Ini adalah estimasi berdasarkan model pelatihan. Hasil aktual dapat bervariasi.")
