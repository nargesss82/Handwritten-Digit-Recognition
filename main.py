# Import Libraries
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout , Input
from tensorflow.keras.utils import to_categorical

# -------------------------
# مرحله 1: دانلود و بررسی داده‌ها
# -------------------------
(X_train, y_train), (X_test, y_test) = mnist.load_data()
print("Training set:", X_train.shape, y_train.shape)
print("Test set:", X_test.shape, y_test.shape)

# نمایش چند تصویر نمونه
plt.figure(figsize=(5,5))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(X_train[i], cmap='gray')
    plt.title(y_train[i])
    plt.axis('off')
plt.show()

# # -------------------------
# # مرحله 2: پیش‌پردازش داده‌ها
# # -------------------------
# نرمال‌سازی
X_train = X_train / 255.0
X_test = X_test / 255.0

# تغییر شکل برای CNN
X_train = X_train.reshape(-1,28,28,1)
X_test = X_test.reshape(-1,28,28,1)

# تبدیل برچسب‌ها به one-hot
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# # -------------------------
# # مرحله 3: طراحی مدل CNN
# # -------------------------
model = Sequential([
    Input(shape=(28,28,1)),  # استفاده از لایه Input
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax')
])

# # -------------------------
# # مرحله 4: کامپایل و آموزش مدل
# # -------------------------
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

# # -------------------------
# # مرحله 5: ارزیابی مدل
# # -------------------------
test_loss, test_acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", test_acc)

# رسم نمودار دقت
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# # -------------------------
# # مرحله 6: پیش‌بینی نمونه‌ها
# # -------------------------
import random
idx = random.randint(0, X_test.shape[0]-1)
sample = X_test[idx].reshape(1,28,28,1)
pred = model.predict(sample)
print("Predicted:", np.argmax(pred))
plt.imshow(X_test[idx].reshape(28,28), cmap='gray')
plt.title(f"Predicted: {np.argmax(pred)}")
plt.axis('off')
plt.show()

# # -------------------------
# # مرحله 7: ذخیره مدل
# # -------------------------
model.save("mnist_cnn_model.h5")
print("Model saved as mnist_cnn_model.h5")
