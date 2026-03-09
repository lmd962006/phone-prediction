import pandas as pd
from code.data_processing import preprocess_and_scale
from code.model import OneVsRestNeuralNetwork

def main():
    # 1. Định nghĩa hằng số (Hyperparameters)
    EPOCHS = 100000  # Nên cân nhắc giảm xuống 10,000 - 20,000 để chạy nhanh hơn khi test
    LEARNING_RATE = 0.1
    NUM_CLASSES = 4
    
    # 2. Tải dữ liệu
    print("Loading data...")
    X_train_raw = pd.read_csv('data/X_train.csv')
    Y_train = pd.read_csv('data/Y_train.csv')
    X_test_raw = pd.read_csv('data/X_test.csv')

    # 3. Tiền xử lý dữ liệu
    print("Preprocessing and scaling data...")
    X_train_scaled, X_test_scaled = preprocess_and_scale(X_train_raw, X_test_raw)

    # Lấy cột nhãn để train
    y_train_values = Y_train['price_range'].values

    # 4. Khởi tạo và huấn luyện mô hình
    print("Initializing Neural Network...")
    input_size = X_train_scaled.shape[1]
    
    model = OneVsRestNeuralNetwork(
        input_size=input_size, 
        hidden_size=4, 
        learning_rate=LEARNING_RATE
    )
    
    # Huấn luyện
    model.fit(X_train_scaled, y_train_values, num_classes=NUM_CLASSES, epochs=EPOCHS)

    # 5. Dự đoán trên tập Test
    print("\nPredicting on test set...")
    final_predictions = model.predict(X_test_scaled, num_classes=NUM_CLASSES)

    # 6. Lưu file kết quả
    print("Saving submission.csv...")
    result_df = pd.DataFrame({
        'id': range(len(final_predictions)), 
        'price_range': final_predictions
    })
    result_df.to_csv('submission.csv', index=False)
    print("Done! Predictions saved successfully.")

if __name__ == "__main__":
    main()