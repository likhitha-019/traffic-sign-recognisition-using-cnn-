import numpy as np
from tensorflow.keras.preprocessing import image

def predict_image(model, img_path, img_size=(32, 32)):
    img = image.load_img(img_path, target_size=img_size)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions)
    return predicted_class, confidence
