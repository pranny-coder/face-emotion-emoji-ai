import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# image size
img_size = 48
batch_size = 64

# training data
train_data = ImageDataGenerator(rescale=1./255)

train_generator = train_data.flow_from_directory(
    "train",
    target_size=(img_size, img_size),
    color_mode="grayscale",
    batch_size=batch_size,
    class_mode="categorical"
)

# test data
test_data = ImageDataGenerator(rescale=1./255)

test_generator = test_data.flow_from_directory(
    "test",
    target_size=(img_size, img_size),
    color_mode="grayscale",
    batch_size=batch_size,
    class_mode="categorical"
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

model = Sequential()

# 1st layer
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)))
model.add(MaxPooling2D(2,2))

# 2nd layer
model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

# 3rd layer
model.add(Conv2D(128, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(7, activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
print("Training started...")

history = model.fit(
    train_generator,
    epochs=10,
    validation_data=test_generator
)

model.save("emotion_model.h5")

print("Model trained and saved!")
