import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Làm sạch dữ liệu: Chuẩn hóa nhãn Yes/No, xử lý missing values.
    """
    df_clean = df.copy()
    
    # 1. Thay thế YES/NO cho toàn bộ bảng
    df_clean = df_clean.replace({
        'YES': 1, 'yes': 1, 'Yes': 1,
        'NO': 0, 'no': 0, 'No': 0
    })
    
    # 2. Xử lý ép kiểu và điền giá trị thiếu (NaN)
    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
        if df_clean[col].nunique() <= 2:
            # Cột nhị phân/ít giá trị: điền bằng Mode
            fill_val = df_clean[col].mode()[0]
        else:
            # Cột thông số liên tục: điền bằng Median
            fill_val = df_clean[col].median()   
            
        df_clean[col] = df_clean[col].fillna(fill_val)
        
    return df_clean

def preprocess_and_scale(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Làm sạch và scale dữ liệu bằng MinMaxScaler.
    """
    # Làm sạch dữ liệu
    X_train_clean = clean_data(X_train) 
    X_test_clean = clean_data(X_test)

    # Khởi tạo scaler
    scaler = MinMaxScaler()

    # Scale dữ liệu (Lưu ý: Chỉ dùng fit_transform cho tập train, tập test dùng transform)
    X_train_scaled = scaler.fit_transform(X_train_clean)
    X_test_scaled = scaler.transform(X_test_clean)

    return X_train_scaled, X_test_scaled