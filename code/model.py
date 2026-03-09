import numpy as np

class OneVsRestNeuralNetwork:
    """
    Mạng Neural Network 1 lớp ẩn tự xây dựng từ đầu (From scratch).
    Sử dụng chiến lược One-Vs-Rest để phân loại đa lớp.
    """
    def __init__(self, input_size=20, hidden_size=4, learning_rate=0.1, random_seed=1836):
        np.random.seed(random_seed)
        self.learning_rate = learning_rate
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Khởi tạo trọng số gốc ban đầu (sẽ copy cho mỗi lớp khi train)
        self.init_w_hidden = np.random.randn(input_size, hidden_size)
        self.init_b_hidden = np.zeros((1, hidden_size))
        self.init_w_out = np.random.randn(hidden_size, 1)
        self.init_b_out = np.zeros((1, 1))
        
        # Dictionary lưu trữ trọng số đã huấn luyện cho từng lớp (0, 1, 2, 3)
        self.trained_models = {}

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def _log_loss(self, y_true, y_pred):
        # Tránh log(0) bằng cách thêm một hằng số epsilon rất nhỏ
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def _train_single_binary_model(self, X, y_binary, epochs, class_label):
        """Huấn luyện mô hình nhị phân cho 1 class cụ thể."""
        w_hidden = self.init_w_hidden.copy()
        b_hidden = self.init_b_hidden.copy()
        w_out = self.init_w_out.copy()
        b_out = self.init_b_out.copy()
        
        num_samples = X.shape[0]

        for epoch in range(epochs):
            # --- Forward Propagation ---
            z_hidden = np.dot(X, w_hidden) + b_hidden
            a_hidden = self._sigmoid(z_hidden)

            z_out = np.dot(a_hidden, w_out) + b_out
            y_hat = self._sigmoid(z_out)

            # --- Backward Propagation ---
            dz_out = y_hat - y_binary
            dw_out = np.dot(a_hidden.T, dz_out) / num_samples
            db_out = np.sum(dz_out, axis=0, keepdims=True) / num_samples
            
            dz_hidden = np.dot(dz_out, w_out.T) * a_hidden * (1 - a_hidden)
            dw_hidden = np.dot(X.T, dz_hidden) / num_samples
            db_hidden = np.sum(dz_hidden, axis=0, keepdims=True) / num_samples

            # --- Update Weights ---
            w_out -= self.learning_rate * dw_out
            b_out -= self.learning_rate * db_out
            w_hidden -= self.learning_rate * dw_hidden
            b_hidden -= self.learning_rate * db_hidden

            # In log mỗi 10,000 vòng lặp cho đỡ rối màn hình
            if epoch % 10000 == 0:
                loss = self._log_loss(y_binary, y_hat)
                print(f"Class {class_label} | Epoch {epoch:6d} | Loss: {loss:.4f}")

        # Lưu lại trọng số sau khi train xong
        return {
            'w_hidden': w_hidden, 'b_hidden': b_hidden,
            'w_out': w_out, 'b_out': b_out
        }

    def fit(self, X_train, y_train_multiclass, num_classes=4, epochs=100000):
        """Huấn luyện tổng thể cho tất cả các lớp."""
        for class_idx in range(num_classes):
            print(f"\n--- Đang huấn luyện cho Class {class_idx} ---")
            # Chuyển đổi nhãn đa lớp thành nhị phân (1 vs Rest)
            y_binary = np.where(y_train_multiclass == class_idx, 1, 0).reshape(-1, 1)
            
            # Train và lưu model
            trained_weights = self._train_single_binary_model(
                X=X_train, y_binary=y_binary, epochs=epochs, class_label=class_idx
            )
            self.trained_models[class_idx] = trained_weights

    def predict_proba(self, X_test, num_classes=4):
        """Dự đoán xác suất cho mỗi class trên tập test."""
        num_samples = X_test.shape[0]
        class_probabilities = np.zeros((num_samples, num_classes))

        for class_idx in range(num_classes):
            weights = self.trained_models[class_idx]
            
            # Chạy forward pass với trọng số đã lưu
            z_hidden = np.dot(X_test, weights['w_hidden']) + weights['b_hidden']
            a_hidden = self._sigmoid(z_hidden)
            z_out = np.dot(a_hidden, weights['w_out']) + weights['b_out']
            y_hat = self._sigmoid(z_out)
            
            # Lưu xác suất vào cột tương ứng của class đó
            class_probabilities[:, class_idx] = y_hat.flatten()
            
        return class_probabilities

    def predict(self, X_test, num_classes=4):
        """Lấy class có xác suất cao nhất làm kết quả dự đoán cuối cùng."""
        probabilities = self.predict_proba(X_test, num_classes)
        return np.argmax(probabilities, axis=1)