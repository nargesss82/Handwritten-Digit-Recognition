# 📘 Handwritten Digit Recognition with CNN (MNIST)
<div dir="rtl"> 

## 📌 معرفی پروژه
این پروژه یک شبکه عصبی کانولوشنی (**CNN**) را روی دیتاست معروف **MNIST** آموزش می‌دهد تا اعداد دست‌نویس (۰ تا ۹) را تشخیص دهد.  
MNIST شامل:
- ۶۰,۰۰۰ تصویر برای آموزش  
- ۱۰,۰۰۰ تصویر برای تست  
هر تصویر ۲۸×۲۸ پیکسل و سیاه‌وسفید است.  

---

## 🛠 پیش‌نیازها
ابتدا مطمئن شوید که پایتون و پکیج‌های زیر نصب شده‌اند:
</div dir="rtl"> 

```bash
pip install tensorflow matplotlib numpy
```

---
<div dir="rtl"> 

## 🚀 مراحل اجرای پروژه

### 🔹 مرحله ۱: بارگذاری داده‌ها
</div dir="rtl"> 

```python
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()
print("Training set:", X_train.shape, y_train.shape)
print("Test set:", X_test.shape, y_test.shape)
```
<div dir="rtl"> 

📌 خروجی:
</div dir="rtl"> 

```
Training set: (60000, 28, 28) (60000,)
Test set: (10000, 28, 28) (10000,)
```

---
<div dir="rtl"> 

### 🔹 مرحله ۲: پیش‌پردازش داده‌ها
- نرمال‌سازی (تبدیل مقادیر پیکسل‌ها به ۰ تا ۱)  
- تبدیل لیبل‌ها به **one-hot encoding**  
</div dir="rtl"> 

```python
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

from tensorflow.keras.utils import to_categorical
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test, 10)
```

---
<div dir="rtl"> 

### 🔹 مرحله ۳: ساخت مدل CNN
</div dir="rtl"> 

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(64, activation="relu"),
    Dropout(0.5),

    Dense(10, activation="softmax")
])
```
<div dir="rtl"> 

📌 **ساختار مدل:**
- **Conv2D + ReLU** → استخراج ویژگی‌ها  
- **MaxPooling2D** → کاهش ابعاد و جلوگیری از overfitting  
- **Flatten** → تبدیل داده‌ها به بردار  
- **Dense** → ترکیب ویژگی‌ها و تصمیم‌گیری  
- **Dropout** → جلوگیری از overfitting  
- **Dense + Softmax** → پیش‌بینی عدد نهایی (۰ تا ۹)

---

### 🔹 مرحله ۴: آموزش مدل
</div dir="rtl"> 

```python
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)
```
<div dir="rtl"> 

📌 در هر **Epoch** نمایش داده می‌شود:  
- `accuracy` → دقت روی داده آموزش  
- `val_accuracy` → دقت روی داده اعتبارسنجی  

---

### 🔹 مرحله ۵: ارزیابی روی داده تست
</div dir="rtl"> 

```python
test_loss, test_acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", test_acc)
```
<div dir="rtl"> 

📌 نمونه خروجی:
</div dir="rtl"> 

```
Test Accuracy: 0.9922
```
<div dir="rtl"> 

یعنی مدل حدود **۹۹٪ دقت** روی داده‌های دیده نشده دارد.

---

### 🔹 مرحله ۶: پیش‌بینی یک تصویر
</div dir="rtl"> 

```python
import numpy as np
import matplotlib.pyplot as plt

index = 123
sample = X_test[index].reshape(1,28,28,1)
prediction = model.predict(sample)
predicted_label = np.argmax(prediction)

plt.imshow(X_test[index].reshape(28,28), cmap="gray")
plt.title(f"Predicted: {predicted_label}")
plt.axis("off")
plt.show()
```
<div dir="rtl"> 

📌 مدل احتمال تعلق تصویر به هر عدد را می‌دهد و بیشترین احتمال به عنوان خروجی انتخاب می‌شود.

---

### 🔹 مرحله ۷: نمایش چند تصویر با پیش‌بینی
</div dir="rtl"> 

```python
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(X_test[i].reshape(28,28), cmap="gray")
    pred = np.argmax(model.predict(X_test[i].reshape(1,28,28,1)))
    plt.title(f"Pred: {pred}")
    plt.axis("off")
plt.show()
```
<div dir="rtl"> 

📌 این کد ۱۰ تصویر تست را نمایش می‌دهد همراه با عدد پیش‌بینی شده.

---

## 📊 تحلیل نتایج

- **Train Accuracy** و **Validation Accuracy** هر دو به ~۹۹٪ رسیدند.  
- **Test Accuracy ~۹۹٪** → مدل روی داده جدید هم عالی عمل می‌کند.  
- **Loss (خطا)** در طول آموزش کاهش پیدا کرد و پایدار شد.  

📌 نمودار دقت:  
- محور افقی → Epoch  
- محور عمودی → Accuracy  
- Train و Validation تقریباً همپوشانی دارند → **overfitting رخ نداده**.  

---

## ✅ جمع‌بندی
- این پروژه نشان می‌دهد که یک **CNN ساده** می‌تواند اعداد دست‌نویس را با دقت بسیار بالا تشخیص دهد.  
- معماری شامل لایه‌های **Conv2D → MaxPooling → Dense → Dropout → Softmax** است.  
- نتیجه نهایی: **دقت بالای ۹۹٪** روی داده تست.  
</div dir="rtl"> 

## 📊 Training Results

### Accuracy
![Accuracy](accuracy.png)

### Loss
![Loss](loss.png)
### 🔎 Analysis of Training Results
<div dir="rtl"> 

- **نمودار Accuracy:**
  - خط آبی (Train Accuracy) نشان می‌دهد که مدل در هر Epoch چقدر روی داده‌های آموزشی دقیق‌تر می‌شود.
  - خط نارنجی (Validation Accuracy) عملکرد مدل روی داده‌های تست است که مدل تاکنون ندیده است.
  - هر دو خط روند صعودی دارند و به حدود **99%** می‌رسند → یعنی مدل هم روی داده‌های آموزش و هم روی داده‌های تست به خوبی یاد گرفته.

- **نمودار Loss:**
  - خط آبی (Train Loss) نشان می‌دهد که خطای مدل در داده‌های آموزشی با گذشت Epoch کاهش پیدا می‌کند.
  - خط نارنجی (Validation Loss) هم همین روند را برای داده‌های تست نشان می‌دهد.
  - کاهش هر دو خط و نزدیک بودن آن‌ها به هم نشان می‌دهد که مدل **Overfitting (بیش‌برازش)** نشده و تعادل خوبی دارد.

✅ نتیجه: مدل روی دیتاست MNIST بسیار خوب آموزش دیده، هم دقت بالا دارد و هم خطای کمی روی داده‌های دیده‌نشده.
